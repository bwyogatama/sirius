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

#include "op/partition/gpu_partition_impl.hpp"

#include "cudf/hugeint_carrier.hpp"
#include "data/data_batch_utils.hpp"
#include "helper/numeric_narrowing.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/key_preparation.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/hashing.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <optional>
#include <ranges>
#include <vector>

namespace sirius {
namespace op {

namespace {

/// Partition number of each row: the MurmurHash3 row hash (seeded with @p seed) modulo
/// @p num_partitions.
std::unique_ptr<cudf::column> partition_ids(cudf::table_view const& input,
                                            int num_partitions,
                                            uint32_t seed,
                                            ::cuda::stream_ref stream)
{
  CUDF_EXPECTS(num_partitions > 0, "hash partition: num_partitions must be positive");
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto const hashes  = cudf::hashing::murmurhash3_x86_32(input, seed, stream, temp_mr);
  cudf::numeric_scalar<uint32_t> const partition_count(
    static_cast<uint32_t>(num_partitions), true, stream, temp_mr);
  auto const ids = cudf::binary_operation(hashes->view(),
                                          partition_count,
                                          cudf::binary_operator::MOD,
                                          cudf::data_type{cudf::type_id::UINT32},
                                          stream,
                                          temp_mr);
  return cudf::cast(ids->view(), cudf::data_type{cudf::type_id::INT32}, stream, temp_mr);
}

/// Compute the row permutation from @p keys, preserving input order inside each partition.
/// Each row has the same partition as in cudf::hash_partition: its MurmurHash3 row hash with
/// @p seed modulo @p num_partitions.
hash_partition_routing make_stable_hash_partition_routing(cudf::table_view const& keys,
                                                          int num_partitions,
                                                          uint32_t seed,
                                                          ::cuda::stream_ref stream,
                                                          rmm::device_async_resource_ref mr)
{
  nvtx_scoped_range routing_range{"hash_partition::stable_routing"};
  auto const temp_mr = cudf::get_current_device_resource_ref();
  auto const ids     = partition_ids(keys, num_partitions, seed, stream);

  // The stable sort of the partition numbers is the gather map, so rows of one partition keep
  // their input order.
  auto row_order = cudf::stable_sorted_order(
    cudf::table_view({ids->view()}), {cudf::order::ASCENDING}, {}, stream, mr);

  // Partition start offsets: the first row of each partition number in the sorted ids.
  nvtx_scoped_range offsets_range{"hash_partition::stable_offsets"};
  auto const sorted_ids = cudf::gather(cudf::table_view({ids->view()}),
                                       row_order->view(),
                                       cudf::out_of_bounds_policy::DONT_CHECK,
                                       stream,
                                       temp_mr);
  cudf::numeric_scalar<int32_t> const first_partition(0, true, stream, temp_mr);
  auto const needles        = cudf::sequence(num_partitions, first_partition, stream, temp_mr);
  auto const device_offsets = cudf::lower_bound(sorted_ids->view(),
                                                cudf::table_view({needles->view()}),
                                                {cudf::order::ASCENDING},
                                                {cudf::null_order::AFTER},
                                                stream,
                                                temp_mr);
  std::vector<cudf::size_type> offsets(static_cast<std::size_t>(num_partitions) + 1,
                                       keys.num_rows());
  CUDF_CUDA_TRY(cudaMemcpyAsync(offsets.data(),
                                device_offsets->view().data<cudf::size_type>(),
                                num_partitions * sizeof(cudf::size_type),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  log::log_noexcept([&] {
    SIRIUS_LOG_TRACE("PARTITION stable offsets: device_offsets_bytes={}, host_offsets_bytes={}",
                     needles->alloc_size() + device_offsets->alloc_size(),
                     offsets.size() * sizeof(cudf::size_type));
    SIRIUS_LOG_TRACE("PARTITION stable routing: permutation_bytes={}", row_order->alloc_size());
  });
  return {std::move(row_order), std::move(offsets)};
}

/// Select only the keys used for hashing. Dictionary keys hash by their decoded strings.
cudf::table_view prepare_hash_keys(cudf::table_view const& input,
                                   std::vector<int> const& key_indices,
                                   std::vector<cudf::data_type> const& cast_types,
                                   std::vector<std::unique_ptr<cudf::column>>& decoded,
                                   std::vector<std::unique_ptr<cudf::column>>& casts,
                                   ::cuda::stream_ref stream,
                                   rmm::device_async_resource_ref mr)
{
  nvtx_scoped_range cast_range{"hash_partition::key_preparation"};
  std::vector<cudf::column_view> keys;
  keys.reserve(key_indices.size());
  [[maybe_unused]] std::size_t decode_bytes = 0;
  [[maybe_unused]] std::size_t cast_bytes   = 0;
  for (std::size_t i = 0; i < key_indices.size(); ++i) {
    auto const index = key_indices[i];
    auto key         = input.column(index);
    if (key.type().id() == cudf::type_id::DICTIONARY32) {
      if (decoded.empty()) { decoded.resize(static_cast<std::size_t>(input.num_columns())); }
      auto& decoded_key = decoded[index];
      if (!decoded_key) {
        decoded_key  = decode_dictionary_carrier(key, stream, mr);
        decode_bytes = memory::saturating_add(decode_bytes, decoded_key->alloc_size());
      }
      key = decoded_key->view();
    }
    if (i < cast_types.size() && cast_types[i].id() != cudf::type_id::EMPTY) {
      // A HUGEINT join key hashes as its INT64 wrap, like its BIGINT partner.
      auto const hugeint_to_int64 =
        key.type() == hugeint_carrier_type() && cast_types[i].id() == cudf::type_id::INT64;
      auto cast = hugeint_to_int64 ? cudf::cast(key, cast_types[i], stream, mr)
                                   : restore_prepared_key(key, cast_types[i], stream, mr);
      if (cast) {
        cast_bytes = memory::saturating_add(cast_bytes, cast->alloc_size());
        casts.push_back(std::move(cast));
        key = casts.back()->view();
      }
    }
    keys.push_back(key);
  }
  log::log_noexcept([&] {
    SIRIUS_LOG_TRACE(
      "PARTITION keys: cast_bytes={}, dictionary_decode_bytes={}", cast_bytes, decode_bytes);
  });
  return cudf::table_view(keys);
}

/// Whether splitting a batch of @p batch_bytes into @p num_partitions copies too many of carrier
/// @p column's keys: each partition copies them whole, which is too much once the keys times the
/// partitions exceed an eighth of the batch.
bool costly_carrier(cudf::column const& column, std::size_t num_partitions, std::size_t batch_bytes)
{
  return column.type().id() == cudf::type_id::DICTIONARY32 &&
         memory::saturating_mul(dictionary_keys_bytes(column), num_partitions) > batch_bytes / 8;
}

std::unique_ptr<cudf::column> gather_column(cudf::column_view const& source,
                                            cudf::column_view const& map,
                                            ::cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  if (map.is_empty()) { return cudf::empty_like(source); }
  nvtx_scoped_range gather_range{"hash_partition::gather_column"};
  auto const scratch = cudf::get_current_device_resource_ref();
  std::optional<rmm::mr::statistics_resource_adaptor> workspace;
#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_TRACE
  log::log_noexcept([&] {
    if (log::get_sink()->should_log(log::level::trace)) {
      workspace.emplace(::cuda::mr::any_resource<::cuda::mr::device_accessible>{scratch});
    }
  });
#endif
  auto output = cudf::gather(
    cudf::table_view({source}),
    map,
    cudf::out_of_bounds_policy::DONT_CHECK,
    cudf::negative_index_policy::NOT_ALLOWED,
    stream,
    cudf::memory_resources{mr, workspace ? rmm::device_async_resource_ref{*workspace} : scratch});
  if (workspace) {
    log::log_noexcept([&] {
      SIRIUS_LOG_TRACE("PARTITION gather: output_bytes={}, workspace_peak_bytes={}, rows={}",
                       output->alloc_size(),
                       workspace->get_bytes_counter().peak,
                       map.size());
    });
  }
  auto columns = output->release();
  return std::move(columns.front());
}

/// The first populated output gives the actual dictionary-key allocation size. If the keys
/// would be copied too many times, decode that column once and gather strings for every output.
std::vector<std::unique_ptr<cudf::column>> gather_dictionary_column(
  cudf::column_view const& source,
  std::vector<cudf::column_view> const& maps,
  std::size_t batch_bytes,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  auto const first = std::ranges::find_if(maps, [](auto const& map) { return !map.is_empty(); });
  if (first == maps.end()) { return gather_hash_partition_column(source, maps, stream, mr); }
  auto initial = gather_column(source, *first, stream, mr);
  if (costly_carrier(*initial, maps.size(), batch_bytes)) {
    initial.reset();
    auto decoded = [&] {
      nvtx_scoped_range decode_range{"hash_partition::payload_dictionary_decode"};
      return decode_dictionary_carrier(source, stream, mr);
    }();
    log::log_noexcept([&] {
      SIRIUS_LOG_TRACE("PARTITION dictionary payload: decoded_bytes={}", decoded->alloc_size());
    });
    return gather_hash_partition_column(decoded->view(), maps, stream, mr);
  }
  std::vector<std::unique_ptr<cudf::column>> result;
  result.reserve(maps.size());
  for (auto it = maps.begin(); it != maps.end(); ++it) {
    result.push_back(it == first ? std::move(initial) : gather_column(source, *it, stream, mr));
  }
  return result;
}

hash_partition_routing make_hash_partition_routing_impl(
  cudf::table_view const& input,
  std::vector<int> const& key_indices,
  std::vector<cudf::data_type> const& key_cast_types,
  std::vector<std::unique_ptr<cudf::column>>& decoded_keys,
  int num_partitions,
  uint32_t seed,
  bool preserve_input_order,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `hash_partition()` should be at least 2");
  }
  if (input.num_rows() == 0 || key_indices.empty()) {
    return {cudf::make_empty_column(cudf::type_id::INT32),
            std::vector<cudf::size_type>(static_cast<std::size_t>(num_partitions) + 1)};
  }

  std::vector<std::unique_ptr<cudf::column>> casts;
  auto const keys =
    prepare_hash_keys(input, key_indices, key_cast_types, decoded_keys, casts, stream, mr);
  if (preserve_input_order && keys.num_columns() == 1) {
    auto const key = keys.column(0);
    if (cudf::is_fixed_width(key.type()) && !cudf::is_floating_point(key.type()) &&
        keys_ascending(key, stream)) {
      return make_stable_hash_partition_routing(keys, num_partitions, seed, stream, mr);
    }
  }

  nvtx_scoped_range routing_range{"hash_partition::routing"};
  auto const temp_mr = cudf::get_current_device_resource_ref();
  cudf::numeric_scalar<cudf::size_type> const first_row(0, true, stream, temp_mr);
  auto const row_ids     = cudf::sequence(input.num_rows(), first_row, stream, temp_mr);
  auto [routed, offsets] = [&] {
    nvtx_scoped_range cudf_range{"hash_partition::unordered_cudf"};
    // Clear an earlier sticky error before cuDF's CUB launch checks.
    (void)cudaGetLastError();
    return cudf::hash_partition(cudf::table_view({row_ids->view()}),
                                keys,
                                num_partitions,
                                cudf::hash_id::HASH_MURMUR3,
                                seed,
                                stream,
                                mr);
  }();
  auto columns = routed->release();
  log::log_noexcept([&] {
    SIRIUS_LOG_TRACE(
      "PARTITION routing: row_id_bytes={}, permutation_bytes={}, host_offsets_bytes={}",
      row_ids->alloc_size(),
      columns.front()->alloc_size(),
      offsets.size() * sizeof(cudf::size_type));
  });
  return {std::move(columns.front()), std::move(offsets)};
}

}  // namespace

std::size_t hash_partition_routing_memory_estimate(std::size_t rows, std::size_t partitions)
{
  // Row IDs and the reordered permutation coexist. Allow for additional row-index
  // arrays during hashing or stable ordering and for device partition offsets.
  return memory::saturating_add(memory::saturating_mul(rows, 4 * sizeof(cudf::size_type)),
                                memory::saturating_mul(partitions, 2 * sizeof(cudf::size_type)));
}

std::size_t hash_partition_memory_estimate(std::size_t bytes,
                                           std::size_t rows,
                                           std::size_t partitions,
                                           std::size_t columns)
{
  auto const byte_allowance = memory::saturating_mul(bytes, 2);
  if (rows == 0) { return byte_allowance; }

  auto const permutation = memory::saturating_mul(rows, sizeof(cudf::size_type));
  auto const routing     = hash_partition_routing_memory_estimate(rows, partitions);
  // Nonempty destinations allocate their data and validity separately. Empty ones have no
  // GPU buffers. Up to one alignment unit of padding per buffer is a conservative allowance.
  auto const padding =
    memory::saturating_mul(memory::saturating_mul(std::min(rows, partitions), columns),
                           2 * rmm::CUDA_ALLOCATION_ALIGNMENT);
  auto const scatter = memory::saturating_add(memory::saturating_add(bytes, permutation), padding);
  return std::max({byte_allowance, routing, scatter});
}

hash_partition_routing make_hash_partition_routing(
  cudf::table_view const& input,
  std::vector<int> const& key_indices,
  std::vector<cudf::data_type> const& key_cast_types,
  int num_partitions,
  uint32_t seed,
  bool preserve_input_order,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> decoded_keys;
  return make_hash_partition_routing_impl(input,
                                          key_indices,
                                          key_cast_types,
                                          decoded_keys,
                                          num_partitions,
                                          seed,
                                          preserve_input_order,
                                          stream,
                                          mr);
}

std::vector<cudf::column_view> hash_partition_maps(cudf::column_view const& row_order,
                                                   std::vector<cudf::size_type> const& offsets,
                                                   ::cuda::stream_ref stream)
{
  std::vector<cudf::size_type> ranges;
  ranges.reserve((offsets.size() - 1) * 2);
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    ranges.push_back(offsets[i - 1]);
    ranges.push_back(offsets[i]);
  }
  return cudf::slice(row_order, ranges, stream);
}

std::vector<std::unique_ptr<cudf::column>> gather_hash_partition_column(
  cudf::column_view const& source,
  std::vector<cudf::column_view> const& maps,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> result;
  result.reserve(maps.size());
  for (auto const& map : maps) {
    result.push_back(gather_column(source, map, stream, mr));
  }
  return result;
}

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::hash_partition(
  const cucascade::read_only_data_batch& input,
  const std::vector<int>& partition_key_idx,
  const std::vector<cudf::data_type>& partition_key_cast_types,
  int num_partitions,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info,
  uint32_t seed,
  bool preserve_input_order)
{
  auto const mr    = memory_space.get_default_allocator();
  auto const table = get_cudf_table_view(input);
  std::vector<std::unique_ptr<cudf::column>> decoded_keys;
  auto const routing     = make_hash_partition_routing_impl(table,
                                                        partition_key_idx,
                                                        partition_key_cast_types,
                                                        decoded_keys,
                                                        num_partitions,
                                                        seed,
                                                        preserve_input_order,
                                                        stream,
                                                        mr);
  auto const maps        = hash_partition_maps(routing.row_order->view(), routing.offsets, stream);
  auto const batch_bytes = input.get_data()->get_size_in_bytes();
  std::vector<std::vector<std::unique_ptr<cudf::column>>> outputs(maps.size());
  for (auto& output : outputs) {
    output.resize(static_cast<std::size_t>(table.num_columns()));
  }
  auto store_column = [&](std::size_t column,
                          std::vector<std::unique_ptr<cudf::column>> scattered) {
    for (std::size_t p = 0; p < outputs.size(); ++p) {
      outputs[p][column] = std::move(scattered[p]);
    }
  };
  // Decoded keys are expanded columns. Scatter and release them first, before building
  // the other destination columns, while retaining their original positions in the output.
  for (std::size_t c = 0; c < decoded_keys.size(); ++c) {
    if (!decoded_keys[c]) { continue; }
    store_column(c, gather_hash_partition_column(decoded_keys[c]->view(), maps, stream, mr));
    decoded_keys[c].reset();
  }
  for (cudf::size_type c = 0; c < table.num_columns(); ++c) {
    if (outputs.front()[c]) { continue; }
    auto const source = table.column(c);
    if (source.type().id() != cudf::type_id::DICTIONARY32) {
      store_column(c, gather_hash_partition_column(source, maps, stream, mr));
    } else if (source.is_empty() &&
               std::ranges::find(partition_key_idx, c) != partition_key_idx.end()) {
      // Routing skips empty input, but an empty dictionary key still produces strings.
      auto const empty = cudf::make_empty_column(cudf::type_id::STRING);
      store_column(c, gather_hash_partition_column(empty->view(), maps, stream, mr));
    } else {
      store_column(c, gather_dictionary_column(source, maps, batch_bytes, stream, mr));
    }
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(outputs.size());
  for (auto& output : outputs) {
    output_batches.push_back(make_compact_data_batch(
      std::make_unique<cudf::table>(std::move(output)), memory_space, stream, telemetry_info));
  }

  return output_batches;
}

std::vector<std::shared_ptr<cucascade::data_batch>> gpu_partition_impl::evenly_partition(
  const cucascade::read_only_data_batch& input,
  int num_partitions,
  ::cuda::stream_ref stream,
  cucascade::memory::memory_space& memory_space,
  const telemetry::batch_telemetry_info& telemetry_info)
{
  // Sanity check.
  if (num_partitions < 2) {
    throw std::runtime_error("`num_partitions` in `evenly_partition()` should be at least 2");
  }

  auto input_table = get_cudf_table_view(input);

  // Compute slice indices
  cudf::size_type partition_num_rows_base = input_table.num_rows() / num_partitions;
  cudf::size_type remainder               = input_table.num_rows() % num_partitions;
  std::vector<cudf::size_type> slice_indices;
  for (int i = 0; i < num_partitions; ++i) {
    cudf::size_type curr_partition_num_rows = partition_num_rows_base + (i < remainder ? 1 : 0);
    slice_indices.push_back(i == 0 ? 0 : slice_indices.back());
    slice_indices.push_back(slice_indices.back() + curr_partition_num_rows);
  }

  // Slice and create separate partitions
  auto const mr               = memory_space.get_default_allocator();
  auto sliced_partition_views = cudf::slice(input_table, slice_indices, stream);
  auto first = std::make_unique<cudf::table>(sliced_partition_views[0], stream, mr);

  // Every partition copies a carrier's keys whole; the first copy owns them, so it knows their size
  // without a sync.
  std::vector<cudf::column_view> columns(input_table.begin(), input_table.end());
  std::vector<std::unique_ptr<cudf::column>> decoded_carriers;
  auto const batch_bytes = input.get_data()->get_size_in_bytes();
  for (cudf::size_type c = 0; c < input_table.num_columns(); ++c) {
    if (!costly_carrier(
          first->get_column(c), static_cast<std::size_t>(num_partitions), batch_bytes)) {
      continue;
    }
    decoded_carriers.push_back(decode_dictionary_carrier(columns[c], stream, mr));
    columns[c] = decoded_carriers.back()->view();
  }
  if (!decoded_carriers.empty()) {
    sliced_partition_views = cudf::slice(cudf::table_view(columns), slice_indices, stream);
    first                  = std::make_unique<cudf::table>(sliced_partition_views[0], stream, mr);
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  for (int i = 0; i < num_partitions; ++i) {
    auto output_partition =
      i == 0 ? std::move(first)
             : std::make_unique<cudf::table>(sliced_partition_views[i], stream, mr);
    output_batches.push_back(
      make_data_batch(std::move(output_partition), memory_space, stream, telemetry_info));
  }

  return output_batches;
}

}  // namespace op
}  // namespace sirius
