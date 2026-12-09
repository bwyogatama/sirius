/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "op/sirius_physical_partition.hpp"

#include "cuda/device_health.hpp"
#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "helper/cuda_launch_error.hpp"
#include "log/logging.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius_context.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/null_mask.hpp>

#include <rmm/aligned.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <thrust/system/system_error.h>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>
#include <string_view>

namespace sirius {
namespace op {

namespace {

using batch_ptr = std::shared_ptr<cucascade::data_batch>;
using columns   = std::vector<std::unique_ptr<cudf::column>>;
using cucascade::gpu_table_representation;
using cucascade::memory::memory_space;

struct owned_partition_input {
  memory_space* space;
  std::size_t bytes;
  cudf::size_type rows;
  std::vector<cudf::data_type> types;
  std::vector<bool> nullable;
};

std::size_t aligned_column_data(cudf::size_type rows, cudf::data_type type)
{
  return rmm::align_up(static_cast<std::size_t>(rows) * cudf::size_of(type),
                       rmm::CUDA_ALLOCATION_ALIGNMENT);
}

std::size_t aligned_column_mask(cudf::size_type rows)
{
  return rmm::align_up(cudf::bitmask_allocation_size_bytes(rows), rmm::CUDA_ALLOCATION_ALIGNMENT);
}

std::optional<owned_partition_input> inspect_owned_input(pipelineable_operator_data const& input)
{
  auto const& batches = input.get_data_batches();
  if (batches.size() != 1 || batches.front().use_count() != 1 ||
      batches.front()->get_subscriber_count() != 0) {
    return std::nullopt;
  }
  auto const& batch = batches.front();
  auto owner        = batch->try_to_read_only();
  if (!owner || batch.use_count() != 2) { return std::nullopt; }
  auto const* gpu = dynamic_cast<gpu_table_representation const*>(owner->get_data());
  if (gpu == nullptr || !gpu->owns_compact_default_allocator_table() ||
      gpu->get_writer_event() == nullptr) {
    return std::nullopt;
  }
  using manager = memory::sirius_memory_reservation_manager;
  auto* space   = owner->get_memory_space();
  if (manager::gpu_allocation_tracking_scope(*space) !=
      manager::allocation_tracking_scope::PER_THREAD) {
    return std::nullopt;
  }
  auto const* allocator = space->get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto upstream         = allocator->get_upstream_resource();
  if (::cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&upstream) == nullptr) {
    return std::nullopt;
  }

  auto const table = gpu->get_table_view();
  if (table.num_rows() == 0 || table.num_columns() == 0) { return std::nullopt; }
  owned_partition_input result{.space    = space,
                               .bytes    = gpu->get_size_in_bytes(),
                               .rows     = table.num_rows(),
                               .types    = {},
                               .nullable = {}};
  result.types.reserve(static_cast<std::size_t>(table.num_columns()));
  result.nullable.reserve(static_cast<std::size_t>(table.num_columns()));
  for (auto const& column : table) {
    // Raw HOST reloading can widen string offsets and temporarily retain both copies. The
    // fixed-width checkpoint path always reloads one set of data and validity buffers.
    if (!cudf::is_fixed_width(column.type()) || column.num_children() != 0 ||
        column.offset() != 0 || column.null_count() < 0) {
      return std::nullopt;
    }
    result.types.push_back(column.type());
    result.nullable.push_back(column.nullable());
  }
  return result;
}

void complete_partition_stream(::cuda::stream_ref stream)
{
  auto const status = cudaStreamSynchronize(stream.get());
  check_cuda_health(status);
  CUDF_CUDA_TRY(status);
}

bool retryable_partition_failure(std::exception_ptr const& failure)
{
  try {
    std::rethrow_exception(failure);
  } catch (rmm::out_of_memory const&) {
    return true;
  } catch (thrust::system_error const& error) {
    return is_retryable_launch_error(static_cast<cudaError_t>(error.code().value()));
  } catch (...) {
    return false;
  }
}

// Batch 0 owns the unread source suffix. A saved retry also holds one permutation batch and
// the completed prefix of each nonempty destination.
class column_partition_input final : public pipelineable_operator_data {
 public:
  column_partition_input(pipelineable_operator_data const& source,
                         owned_partition_input layout,
                         partition_spec const& spec,
                         std::size_t num_partitions)
    : pipelineable_operator_data(source.get_data_batches(), source.get_position()),
      _layout(std::move(layout)),
      _num_partitions(num_partitions),
      _simple_routing(!spec.preserve_input_order)
  {
    for (std::size_t i = 0; _simple_routing && i < spec.key_cast_types.size(); ++i) {
      auto const cast = spec.key_cast_types[i];
      auto const key  = static_cast<std::size_t>(spec.key_columns[i]);
      _simple_routing = cast.id() == cudf::type_id::EMPTY ||
                        (key < _layout.types.size() && cast == _layout.types[key]);
    }
    adopt_row_identity(source);
    set_preferred_device_id(_layout.space->get_device_id());
  }

  bool allow_compressed_spill() const noexcept override { return false; }
  bool exclude_from_memory_history() const noexcept override { return true; }
  std::size_t get_retry_checkpoint_progress() const noexcept override { return _next_column; }
  std::size_t get_estimated_size_in_bytes() const override { return _layout.bytes; }
  std::optional<std::size_t> processing_peak_memory_estimate(
    memory_space const* target_space) const override;
  std::optional<input_materialization_estimate> materialization_memory_estimate(
    memory_space const* target_space) const override;
  bool progressive() const noexcept { return _progressive; }

  void prepare_for_processing(memory_space const* space, ::cuda::stream_ref stream) override
  {
    _progressive = space == nullptr || space == _layout.space;
    if (!_progressive && _next_column != 0) {
      throw std::logic_error("PARTITION checkpoint must resume in its original GPU space");
    }
    pipelineable_operator_data::prepare_for_processing(space ? space : _layout.space, stream);
  }

  std::vector<batch_ptr> partition(partition_spec const& spec,
                                   int num_partitions,
                                   ::cuda::stream_ref stream,
                                   telemetry::batch_telemetry_info const& telemetry) const;

 private:
  owned_partition_input _layout;
  std::size_t _num_partitions;
  bool _simple_routing;
  mutable std::size_t _next_column = 0;
  mutable std::vector<cudf::size_type> _offsets;
  bool _progressive = false;
};

std::optional<std::size_t> column_partition_input::processing_peak_memory_estimate(
  memory_space const* target_space) const
{
  if (target_space != nullptr && target_space != _layout.space) { return std::nullopt; }

  auto const fresh = _next_column == 0;
  // Keep the general cold estimate when key casts or stable ordering may need extra workspace.
  if (fresh && !_simple_routing) { return std::nullopt; }

  // Allocating one buffer in each nonempty destination adds at most one alignment unit
  // per destination after the first. The 64-byte cuDF mask padding divides this alignment.
  auto const padding = fresh
                         ? memory::saturating_mul(
                             std::min(_num_partitions, static_cast<std::size_t>(_layout.rows)) - 1,
                             rmm::CUDA_ALLOCATION_ALIGNMENT)
                         : 0;

  // Fixed-width data gathers use DeviceTransform without workspace. Nullable gathers
  // may also allocate a mask-pointer array, a device column view, and valid-row counts.
  constexpr auto gather_metadata_bytes = 4 * rmm::CUDA_ALLOCATION_ALIGNMENT;
  std::size_t largest_output           = 0;
  std::size_t growth                   = 0;
  std::size_t scratch                  = 0;
  for (auto c = _next_column; c < _layout.types.size(); ++c) {
    auto const type        = _layout.types[c];
    auto const nullable    = _layout.nullable[c];
    auto const source_data = aligned_column_data(_layout.rows, type);
    std::size_t output     = 0;
    if (fresh) {
      output = memory::saturating_add(source_data, padding);
      if (nullable) {
        output = memory::saturating_add(
          output, memory::saturating_add(aligned_column_mask(_layout.rows), padding));
      }
    } else {
      for (std::size_t p = 1; p < _offsets.size(); ++p) {
        auto const rows = _offsets[p] - _offsets[p - 1];
        if (rows == 0) { continue; }
        output = memory::saturating_add(output, aligned_column_data(rows, type));
        if (nullable) { output = memory::saturating_add(output, aligned_column_mask(rows)); }
      }
    }
    largest_output = std::max(largest_output, output);
    if (nullable) { scratch = gather_metadata_bytes; }

    // Only earlier columns can leave extra output live during a gather. Credit source data
    // alone because a raw HOST reload can drop an all-valid source mask.
    if (c + 1 < _layout.types.size() && output > source_data) {
      growth = memory::saturating_add(growth, output - source_data);
    }
  }
  auto const gather =
    memory::saturating_add(memory::saturating_add(largest_output, growth), scratch);
  // The saved permutation and output prefixes are already resident or counted under reload.
  if (!fresh) { return gather; }

  auto const permutation = aligned_column_data(_layout.rows, cudf::data_type{cudf::type_id::INT32});
  return std::max(hash_partition_routing_memory_estimate(_layout.rows, _num_partitions),
                  memory::saturating_add(gather, permutation));
}

std::optional<input_materialization_estimate>
column_partition_input::materialization_memory_estimate(memory_space const* target_space) const
{
  if (target_space != nullptr && target_space != _layout.space) { return std::nullopt; }
  std::size_t bytes = 0;
  for (auto const& batch : get_data_batches()) {
    auto const ro = batch->to_read_only();
    if (ro.get_memory_space() == _layout.space) { continue; }

    auto const* data = ro.get_data();
    auto const* host = dynamic_cast<cucascade::host_data_representation const*>(data);
    auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(data);
    if (disk == nullptr && (host == nullptr || !host->get_host_table())) { return std::nullopt; }
    auto const& columns =
      disk != nullptr ? disk->get_disk_table().columns : host->get_host_table()->columns;
    for (auto const& column : columns) {
      auto const type = cudf::data_type{static_cast<cudf::type_id>(column.type_id)};
      bytes           = memory::saturating_add(bytes, aligned_column_data(column.num_rows, type));
      if (column.has_null_mask && (host == nullptr || column.null_count > 0)) {
        bytes = memory::saturating_add(bytes, aligned_column_mask(column.num_rows));
      }
    }
  }
  // Fixed-width raw uploads or reads allocate their final data and mask buffers directly.
  return input_materialization_estimate{.retained_bytes = bytes, .peak_bytes = bytes};
}

std::vector<batch_ptr> column_partition_input::partition(
  partition_spec const& spec,
  int num_partitions,
  ::cuda::stream_ref stream,
  telemetry::batch_telemetry_info const& telemetry) const
{
  auto read_only      = get_read_only_batches();
  auto const start    = _next_column;
  auto& space         = *_layout.space;
  auto const mr       = space.get_default_allocator();
  auto const& batches = get_data_batches();
  batch_ptr route_batch;
  if (start == 0) {
    auto routing = make_hash_partition_routing(get_cudf_table_view(read_only.front()),
                                               spec.key_columns,
                                               spec.key_cast_types,
                                               num_partitions,
                                               cudf::DEFAULT_HASH_SEED,
                                               spec.preserve_input_order,
                                               stream,
                                               mr);
    columns route_columns;
    route_columns.push_back(std::move(routing.row_order));
    route_batch =
      make_data_batch(std::make_unique<cudf::table>(std::move(route_columns)), space, stream, {});
    _offsets = std::move(routing.offsets);
  } else {
    route_batch = batches[1];
  }

  // Keep the permutation pinned for the whole scatter, including when it was reloaded.
  auto route      = start == 0 ? route_batch->to_read_only() : std::move(read_only[1]);
  auto const maps = hash_partition_maps(get_cudf_table_view(route).column(0), _offsets, stream);
  std::vector<cudf::column_view> populated_maps;
  populated_maps.reserve(maps.size());
  for (auto const& map : maps) {
    if (!map.is_empty()) { populated_maps.push_back(map); }
  }

  auto const count = _layout.types.size();
  std::vector<columns> prefixes(populated_maps.size());
  std::vector<batch_ptr> prefix_batches;
  std::vector<gpu_table_checkpoint> prefix_checkpoints;
  std::vector<cucascade::mutable_data_batch> prefix_owners;
  prefix_batches.reserve(prefixes.size());
  prefix_checkpoints.reserve(prefixes.size());
  prefix_owners.reserve(prefixes.size());
  if (start == 0) { reserve_retry_batches(prefixes.size() + 1); }
  for (std::size_t i = 0; i < prefixes.size(); ++i) {
    prefixes[i].reserve(count);
    prefix_checkpoints.emplace_back(space);
    auto& checkpoint = prefix_checkpoints.back();
    checkpoint.representation->record_writer_event(stream);
    if (start == 0) {
      // The new batch already holds the preallocated checkpoint. It won't be read until
      // fill() has installed the completed columns and the batch has entered the retry input.
      prefix_batches.push_back(
        cucascade::data_batch::make(get_next_batch_id(), std::move(checkpoint.representation)));
    } else {
      prefix_batches.push_back(batches[i + 2]);
    }
  }
  gpu_table_checkpoint source_checkpoint(space);
  source_checkpoint.representation->record_writer_event(stream);
  std::vector<batch_ptr> output;
  output.reserve(maps.size());

  // The task exclusively claimed these batches. Release prepared reader locks before taking
  // mutable access, which also waits for any registered reads from previous GPU streams.
  read_only.clear();
  remove_read_only_lock();
  auto source_owner = batches.front()->to_mutable();
  for (auto const& prefix : prefix_batches) {
    prefix_owners.push_back(prefix->to_mutable());
  }
  columns source;
  bool source_taken          = false;
  std::size_t prefixes_taken = 0;
  auto clear_consumed_input  = [&] {
    if (source_taken) { source_checkpoint.install(source_owner, {}); }
    for (std::size_t i = 0; i < prefixes_taken; ++i) {
      prefix_checkpoints[i].install(prefix_owners[i], {});
    }
  };
  auto next = start;
  try {
    source =
      source_owner.get_data()->cast<gpu_table_representation>().release_table(stream)->release();
    source_taken = true;
    if (start != 0) {
      for (; prefixes_taken < prefixes.size(); ++prefixes_taken) {
        auto previous = prefix_owners[prefixes_taken]
                          .get_data()
                          ->cast<gpu_table_representation>()
                          .release_table(stream)
                          ->release();
        std::move(previous.begin(), previous.end(), std::back_inserter(prefixes[prefixes_taken]));
      }
    }
    for (; next < count; ++next) {
      auto& column  = source[next - start];
      auto gathered = gather_hash_partition_column(column->view(), populated_maps, stream, mr);
      for (std::size_t i = 0; i < prefixes.size(); ++i) {
        prefixes[i].push_back(std::move(gathered[i]));
      }
      // The async pool orders the free after every destination's gather on this task stream.
      column.reset();
    }
  } catch (...) {
    auto const failure = std::current_exception();
    // Keep the permutation and any outstanding reads alive through the drain. Once it
    // succeeds, no writes to a restored batch are pending, so the pre-recorded events are
    // sufficient for spill and preparation. Do not allocate an event while handling OOM.
    complete_partition_stream(stream);
    if (!retryable_partition_failure(failure)) {
      clear_consumed_input();
      std::rethrow_exception(failure);
    }

    if (source_taken) {
      source.erase(source.begin(), source.begin() + static_cast<std::ptrdiff_t>(next - start));
      source_checkpoint.install(source_owner, std::move(source));
    }
    if (start == 0 && next != 0) {
      for (std::size_t i = 0; i < prefixes.size(); ++i) {
        prefix_checkpoints[i].fill(std::move(prefixes[i]));
      }
      append_retry_batch(std::move(route_batch));
      for (auto& batch : prefix_batches) {
        append_retry_batch(std::move(batch));
      }
    } else {
      for (std::size_t i = 0; i < prefixes_taken; ++i) {
        prefix_checkpoints[i].install(prefix_owners[i], std::move(prefixes[i]));
      }
    }
    _next_column = next;
    std::rethrow_exception(failure);
  }

  // Build and record the outputs while the gathers can still be running. The route's read
  // lock remains held until this stream is drained, including when output wrapping fails.
  try {
    std::size_t populated = 0;
    for (auto const& map : maps) {
      if (map.is_empty()) {
        columns empty;
        empty.reserve(count);
        for (auto const type : _layout.types) {
          empty.push_back(cudf::make_empty_column(type));
        }
        output.push_back(make_data_batch(
          std::make_unique<cudf::table>(std::move(empty)), space, stream, telemetry));
      } else {
        output.push_back(
          make_compact_data_batch(std::make_unique<cudf::table>(std::move(prefixes[populated++])),
                                  space,
                                  stream,
                                  telemetry));
      }
    }
  } catch (...) {
    auto const failure = std::current_exception();
    complete_partition_stream(stream);
    clear_consumed_input();
    // The source is fully consumed, and some prefixes may already have been installed in
    // output batches. Never let a retryable exception escape from this terminal stage.
    if (retryable_partition_failure(failure)) {
      std::throw_with_nested(std::runtime_error("Could not finish outputs for PARTITION"));
    }
    std::rethrow_exception(failure);
  }
  complete_partition_stream(stream);
  clear_consumed_input();
  return output;
}

constexpr bool producer_requires_full_partition_input(SiriusPhysicalOperatorType type) noexcept
{
  switch (type) {
    case SiriusPhysicalOperatorType::PARTITION:
    case SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE:
    case SiriusPhysicalOperatorType::TOP_N:
    case SiriusPhysicalOperatorType::SORT_PARTITION: return true;
    default: return false;
  }
}

}  // namespace

const char* sirius_physical_partition::sizing_basis_name(sizing_basis basis)
{
  switch (basis) {
    case sizing_basis::measured: return "measured";
    case sizing_basis::upstream_complete: return "upstream-complete";
    case sizing_basis::projected: return "projected";
  }
  return "unknown";
}

sirius_physical_partition::sirius_physical_partition(duckdb::vector<sirius::logical_type> types,
                                                     std::size_t estimated_cardinality,
                                                     partition_spec spec,
                                                     MemoryBarrierType input_barrier,
                                                     duckdb::SiriusContext* observer,
                                                     bool enable_size_estimation)
  : sirius_physical_operator(TYPE, std::move(types), estimated_cardinality),
    _spec(std::move(spec)),
    _input_barrier(input_barrier),
    _compressed_materialization_observer(observer),
    _enable_size_estimation(enable_size_estimation)
{
  if (_spec.mode != partition_mode::hash && _spec.mode != partition_mode::single) {
    throw std::invalid_argument("partition input specification must be hash or single");
  }
  if (_spec.mode == partition_mode::hash && _spec.key_columns.empty()) {
    throw std::invalid_argument("hash partition requires keys");
  }
  if (_spec.mode == partition_mode::single && !_spec.key_columns.empty()) {
    throw std::invalid_argument("single-destination partition cannot have hash keys");
  }
  if (!_spec.key_cast_types.empty() && _spec.key_cast_types.size() != _spec.key_columns.size()) {
    throw std::invalid_argument("partition key/cast count mismatch");
  }
  for (auto key : _spec.key_columns) {
    if (key < 0 || static_cast<std::size_t>(key) >= this->types.size()) {
      throw std::invalid_argument("partition key is outside the input schema");
    }
  }
}

std::string sirius_physical_partition::get_name() const { return "PARTITION"; }

bool sirius_physical_partition::is_source() const { return true; }

bool sirius_physical_partition::is_sink() const { return true; }

void sirius_physical_partition::build_pipelines(pipeline::sirius_pipeline& current,
                                                pipeline::sirius_meta_pipeline& meta_pipeline)
{
  // PARTITION is always its own single-operator pipeline. The child is guaranteed to be
  // a sink (its `_parent_op` is this PARTITION, so the base `is_sink()` returns true), so
  // create our own meta and let the child's protocol build its own boundary.
  D_ASSERT(children.size() == 1);
  D_ASSERT(children[0]->is_sink());
  auto& partition_meta = meta_pipeline.create_child_meta_pipeline(current, *this);
  children[0]->build_pipelines(*partition_meta.get_base_pipeline(), partition_meta);
}

MemoryBarrierType sirius_physical_partition::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  // Producer protocol takes precedence over the explicitly declared ingress preference.
  if (producer.type == SiriusPhysicalOperatorType::ORDER_BY) {
    return sirius_physical_operator::input_barrier_for(producer);
  }
  if (producer_requires_full_partition_input(producer.type)) { return MemoryBarrierType::FULL; }
  return _input_barrier;
}

std::unique_ptr<operator_data> sirius_physical_partition::execute(const operator_data& input_data,
                                                                  ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_partition::execute"};
  auto const& input     = dynamic_cast<pipelineable_operator_data const&>(input_data);
  auto const* owned     = dynamic_cast<column_partition_input const*>(&input);
  auto const checkpoint = owned != nullptr && owned->get_retry_checkpoint_progress() != 0;
  auto input_batches    = input.get_read_only_batches();
  if (input_batches.empty() || (!checkpoint && input_batches.size() != 1)) {
    throw std::runtime_error("We expect only one input batch for partition operator " +
                             std::to_string(this->get_operator_id()));
  }
  auto const routing = layout();
  if (!routing) {
    throw std::runtime_error("Num partitions was not set in sirius_physical_partition operator " +
                             std::to_string(this->get_operator_id()));
  }

  auto const count           = static_cast<int>(routing->placement->num_partitions());
  auto const& input_batch_ro = input_batches[0];
  // INVARIANT: gpu_pipeline_task::execute prepares this batch on its reservation space.
  auto* space            = input_batch_ro.get_memory_space();
  auto const input_bytes = !_enable_size_estimation ? 0
                           : owned != nullptr       ? owned->get_estimated_size_in_bytes()
                           : input_batch_ro.get_data() != nullptr
                             ? input_batch_ro.get_data()->get_size_in_bytes()
                             : 0;

  auto record_actual_bytes = [&] {
    // Only successful executions contribute to the final projection-error report. In particular,
    // an OOM-rescheduled task must not count the same input once for every attempt.
    if (_enable_size_estimation) {
      _actual_bytes.fetch_add(input_bytes, std::memory_order_relaxed);
    }
  };

  // Broadcast mode never hash-partitions: the build side replicates its (small) batch to every
  // slot and the probe side streams through unpartitioned. In both cases execute() just forwards
  // the input batches; the fan-out to slots happens in sink().
  if (routing->mode != partition_mode::hash || count < 2) {
    std::vector<std::size_t> destinations;
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    auto add = [&](std::size_t destination) {
      destinations.push_back(destination);
      batches.push_back(input.get_data_batches().front());
    };
    if (routing->mode == partition_mode::broadcast) {
      for (std::size_t i = 0; i < routing->placement->num_partitions(); ++i) {
        add(i);
      }
    } else if (routing->mode == partition_mode::local) {
      std::optional<std::size_t> device;
      if (space != nullptr && space->get_tier() == cucascade::memory::Tier::GPU) {
        device = routing->placement->first_partition_for_device(space->get_device_id());
        if (!device) {
          SIRIUS_LOG_WARN(
            "sirius_physical_partition id {}: batch on GPU {} has no slot in local placement {}; "
            "using slot 0",
            this->get_operator_id(),
            space->get_device_id(),
            routing->placement->to_string());
        }
      }
      add(device.value_or(0));
    } else {
      add(0);
    }
    auto result =
      std::make_unique<routed_operator_data>(std::move(batches), std::move(destinations));
    record_actual_bytes();
    return result;
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> partitioned_results;
  std::optional<std::uint64_t> publication_id;
  // Narrow-passthrough observability: count input columns whose actual carrier is narrower
  // than the native mapping of this operator's logical schema. The event reports actual batch
  // types, so a regression anywhere in the narrow-carrier chain drops it to zero.
  if (!checkpoint && has_physical_overrides() && _compressed_materialization_observer != nullptr) {
    auto& publisher = _compressed_materialization_observer->get_event_publisher();
    // Inspect columns only when someone observes this activity.
    if (publisher.has_subscribers(sirius::event::event_type::compressed_materialization)) {
      auto const view = get_cudf_table_view(input_batch_ro);
      auto const width =
        std::min<std::size_t>(static_cast<std::size_t>(view.num_columns()), types.size());
      uint64_t narrow_columns = 0;
      for (std::size_t column_idx = 0; column_idx < width; ++column_idx) {
        auto const actual = view.column(static_cast<cudf::size_type>(column_idx)).type();
        // An alternate carrier (a widened SUM partial) is wider, not narrow.
        if (actual != sirius::require_cudf_type(types[column_idx]) &&
            !is_alternate_physical_type(column_idx, actual)) {
          ++narrow_columns;
        }
      }
      if (narrow_columns > 0) {
        publisher.publish_compressed_materialization(
          sirius::event::compressed_materialization_activity::partition_narrow_columns,
          narrow_columns);
      }
    }
  }
  // Contribute to the accumulated filter before scattering to partitions.
  if (_input_observer) {
    publication_id = _input_observer->before_transform(input, input_batch_ro, stream);
  }
  if (owned != nullptr && owned->progressive()) {
    input_batches.clear();
    partitioned_results = owned->partition(_spec, count, stream, batch_telemetry());
  } else {
    partitioned_results = gpu_partition_impl::hash_partition(input_batch_ro,
                                                             _spec.key_columns,
                                                             _spec.key_cast_types,
                                                             count,
                                                             stream,
                                                             *space,
                                                             batch_telemetry(),
                                                             cudf::DEFAULT_HASH_SEED,
                                                             _spec.preserve_input_order);
  }
  std::vector<std::size_t> destinations(partitioned_results.size());
  std::iota(destinations.begin(), destinations.end(), std::size_t{0});
  auto result =
    std::make_unique<routed_operator_data>(std::move(partitioned_results), std::move(destinations));
  if (publication_id) { _input_observer->after_transform(*publication_id, *space, stream); }
  record_actual_bytes();
  return result;
}

void sirius_physical_partition::sink(operator_data const& input_data, ::cuda::stream_ref)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_partition::sink"};
  auto const& output = dynamic_cast<routed_operator_data const&>(input_data);
  auto const routing = layout();
  if (!routing) { throw std::logic_error("partition sink has no layout"); }
  auto const& batches = output.get_data_batches();
  for (std::size_t i = 0; i < batches.size(); ++i) {
    auto const destination = output.destinations()[i];
    if (destination >= routing->placement->num_partitions()) {
      throw std::out_of_range("partition output destination is outside the layout");
    }
    for (auto const& next : next_port_after_sink) {
      next.next_operator->push_data_batch_partitioned(
        next.next_operator_port_name, batches[i], destination);
    }
  }
}

namespace {

/// `rows * (to_bytes / from_bytes)`, saturating; zero when `from_bytes` is zero.
uint64_t scale_rows(uint64_t rows, uint64_t to_bytes, uint64_t from_bytes)
{
  if (from_bytes == 0 || rows == 0) { return 0; }
  double const scaled =
    static_cast<double>(rows) * (static_cast<double>(to_bytes) / static_cast<double>(from_bytes));
  constexpr double kMaxRows = 9.0e18;  // Within uint64_t.
  if (!(scaled < kMaxRows)) { return static_cast<uint64_t>(kMaxRows); }
  return static_cast<uint64_t>(std::llround(scaled));
}

}  // namespace

partition_input_stats sirius_physical_partition::compute_input_totals()
{
  if (ports.find("default") == ports.end()) {
    throw std::runtime_error(
      "sirius_physical_partition::compute_input_totals() did not find default repo for id " +
      std::to_string(this->get_operator_id()));
  }
  auto& repo                   = ports.at("default")->repo;
  auto batch_ids               = repo->get_batch_ids(0);
  partition_input_stats totals = {};
  uint64_t counted_bytes       = 0;
  uint64_t uncounted_bytes     = 0;
  for (auto batch_id : batch_ids) {
    auto batch = repo->get_data_batch_by_id(batch_id, 0);
    if (batch) {
      auto ro = batch->to_read_only();
      if (ro.get_data()) {
        auto const bytes         = ro.get_data()->get_uncompressed_data_size_in_bytes();
        totals.bytes             = memory::saturating_add(totals.bytes, bytes);
        totals.resident_bytes    = memory::saturating_add(*totals.resident_bytes, bytes);
        auto const measured_rows = representation_num_rows(*ro.get_data());
        if (totals.measured_rows) {
          totals.measured_rows = measured_rows ? std::optional<uint64_t>{memory::saturating_add(
                                                   *totals.measured_rows, *measured_rows)}
                                               : std::nullopt;
        }
        if (auto const rows = representation_num_rows(ro.get_data())) {
          totals.rows += *rows;
          counted_bytes += bytes;
        } else {
          uncounted_bytes += bytes;
        }
      } else {
        totals.measured_rows = std::nullopt;
      }
    }
  }
  totals.rows += scale_rows(totals.rows, uncounted_bytes, counted_bytes);
  return totals;
}

std::optional<uint64_t> sirius_physical_partition::estimated_total_input_bytes()
{
  if (!_enable_size_estimation) { return std::nullopt; }
  if (ports.size() != 1) { return std::nullopt; }

  if (!_size_estimate.has_value()) {
    _size_estimate = pipeline::estimate_port_total_input_bytes(*this, ports.begin()->first);
    if (!_size_estimate.has_value()) { return std::nullopt; }
    SIRIUS_LOG_DEBUG(
      "sirius_physical_partition id {} projected {} bytes on its input port (exact={}, hops={}, "
      "samples={})",
      this->get_operator_id(),
      _size_estimate->bytes,
      _size_estimate->exact,
      _size_estimate->hops,
      _size_estimate->ratio_samples);
  }

  // An estimate cannot invalidate bytes already received.
  return std::max(static_cast<uint64_t>(_size_estimate->bytes), compute_total_bytes());
}

void sirius_physical_partition::set_layout(partition_layout resolved)
{
  std::lock_guard guard(lock);
  if (resolved.placement->num_partitions() >
      static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("partition destination count exceeds the kernel limit");
  }
  if (resolved.mode == partition_mode::hash && _spec.mode != partition_mode::hash) {
    throw std::invalid_argument("hash layout requires hash input keys");
  }
  auto const installed = layout();
  if (installed) {
    if (installed->mode != resolved.mode || *installed->placement != *resolved.placement) {
      throw std::logic_error("partition layout is already resolved differently");
    }
    // A fixed layout may have been declared before repository materialization. Reapply its
    // original placement to endpoints once they exist, retaining the immutable routing decision.
    resolved = *installed;
  }
  auto placement = resolved.placement;
  for (auto const& next : next_port_after_sink) {
    if (auto* receiver =
          dynamic_cast<sirius_physical_partition_consumer_operator*>(next.next_operator)) {
      receiver->set_placement(placement);
    }
    auto* port = next.next_operator->try_get_port(next.next_operator_port_name);
    if (port && port->repo && placement->num_partitions() > port->repo->num_partitions()) {
      port->repo->set_num_partitions(placement->num_partitions());
    }
  }
  if (!installed) {
    _layout.store(std::make_shared<partition_layout const>(std::move(resolved)),
                  std::memory_order_release);
  }
}

bool sirius_physical_partition::input_complete() const
{
  return std::all_of(get_ports().begin(), get_ports().end(), [](auto const& p) {
    return !p->src_pipeline || p->src_pipeline->is_pipeline_finished();
  });
}

bool sirius_physical_partition::input_empty() const
{
  return std::all_of(get_ports().begin(), get_ports().end(), [](auto const& p) {
    return !p->repo || p->repo->total_size() == 0;
  });
}

std::optional<task_creation_hint> sirius_physical_partition::sizing_hint()
{
  std::lock_guard guard(lock);
  if (_enable_size_estimation && !estimated_total_input_bytes() && !input_complete()) {
    auto* source = ports.begin()->second->src_pipeline.get();
    if (source != nullptr) {
      return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                                &source->get_operators()[0].get()};
    }
  }
  return sirius_physical_operator::get_next_task_hint();
}

partition_input_stats sirius_physical_partition::input_statistics(bool use_estimate)
{
  std::lock_guard guard(lock);
  auto received  = compute_input_totals();
  auto estimated = use_estimate ? estimated_total_input_bytes() : std::nullopt;
  _sizing_bytes  = estimated.value_or(received.bytes);
  _sizing_basis  = !estimated              ? sizing_basis::measured
                   : _size_estimate->exact ? sizing_basis::upstream_complete
                                           : sizing_basis::projected;
  return {_sizing_bytes,
          estimated ? scale_rows(received.rows, *estimated, received.bytes) : received.rows,
          estimated ? std::nullopt : received.measured_rows,
          estimated ? std::nullopt : received.resident_bytes};
}

std::optional<task_creation_hint> sirius_physical_partition::get_next_task_hint()
{
  if (_exchange) {
    // A right-family build can publish before the complete probe fixes the layout. Follow only
    // the installed build stage and do not add a dependency through the sizing input.
    if (!layout() && !_exchange->is_sizing_input(*this) && children.size() == 1 &&
        children.front()->type == SiriusPhysicalOperatorType::BUILD_FILTER && ports.size() == 1) {
      auto const* input = ports.begin()->second;
      if (input->src_pipeline && !input->src_pipeline->is_pipeline_finished()) {
        auto* producer = &(input->src_pipeline->get_operators()[0].get());
        return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA, producer};
      }
    }
    if (auto readiness = _exchange->hint()) { return readiness; }
  } else {
    auto const fixed = layout();
    if (!fixed) {
      throw std::logic_error("partition has neither a fixed layout nor an input policy");
    }
    set_layout(*fixed);
  }
  return sirius_physical_operator::get_next_task_hint();
}

std::unique_ptr<operator_data> sirius_physical_partition::get_next_task_input_data()
{
  if (_exchange) {
    if (_exchange->prepare()) { return nullptr; }
  } else {
    auto const fixed = layout();
    if (!fixed) {
      throw std::logic_error("partition has neither a fixed layout nor an input policy");
    }
    set_layout(*fixed);
  }
  if (_input_observer && !_input_observer->before_claim()) { return nullptr; }
  auto input          = sirius_physical_operator::get_next_task_input_data();
  auto const resolved = layout();
  if (!input || !resolved || resolved->mode != partition_mode::hash ||
      resolved->placement->num_partitions() < 2 || _input_observer || !port_directive().empty()) {
    return input;
  }
  auto const& batches = dynamic_cast<pipelineable_operator_data const&>(*input);
  try {
    if (auto owned = inspect_owned_input(batches)) {
      return std::make_unique<column_partition_input>(
        batches, std::move(*owned), _spec, resolved->placement->num_partitions());
    }
  } catch (std::bad_alloc const&) {
    // Admission reads metadata only. Leave the original payload in place on host OOM.
  }
  return input;
}

void sirius_physical_partition::on_input_batch_pushed(std::string_view port,
                                                      cucascade::data_batch& batch)
{
  if (_input_observer) { _input_observer->on_arrival(port, batch); }
}

void sirius_physical_partition::on_finalize_operator()
{
  if (_input_observer) { _input_observer->finalize_input(); }
  if (!_enable_size_estimation) { return; }
  std::lock_guard<std::mutex> guard(lock);
  auto const actual = _actual_bytes.load(std::memory_order_relaxed);

  if (_sizing_basis == sizing_basis::measured) {
    SIRIUS_LOG_INFO(
      "sirius_physical_partition id {} size estimate: sized from measured input ({} bytes); "
      "no projection was available; partitions {}",
      this->get_operator_id(),
      _sizing_bytes,
      layout() ? layout()->placement->num_partitions() : 0);
    return;
  }

  double const error_pct = actual == 0
                             ? 0.0
                             : (static_cast<double>(_sizing_bytes) - static_cast<double>(actual)) /
                                 static_cast<double>(actual) * 100.0;
  SIRIUS_LOG_INFO(
    "sirius_physical_partition id {} size estimate: sized from {} {} bytes (exact={}, hops={}, "
    "samples={}), actual {} bytes, error {:+.1f}%, partitions {}",
    this->get_operator_id(),
    sizing_basis_name(_sizing_basis),
    _sizing_bytes,
    _size_estimate.has_value() && _size_estimate->exact,
    _size_estimate.has_value() ? _size_estimate->hops : 0,
    _size_estimate.has_value() ? _size_estimate->ratio_samples : 0,
    actual,
    error_pct,
    layout() ? layout()->placement->num_partitions() : 0);
}

std::size_t sirius_physical_partition::no_history_peak_memory_estimate(
  input_stats const& stats) const
{
  auto const resolved = layout();
  if (resolved &&
      (resolved->mode != partition_mode::hash || resolved->placement->num_partitions() == 1)) {
    return 0;
  }
  auto const partitions = resolved ? resolved->placement->num_partitions() : 0;
  return hash_partition_memory_estimate(
    stats.bytes, stats.rows.value_or(0), partitions, types.size());
}

}  // namespace op
}  // namespace sirius
