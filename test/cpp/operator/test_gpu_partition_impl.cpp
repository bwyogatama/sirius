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

#include "catch.hpp"
#include "data/data_batch_utils.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "operator/operator_type_traits.hpp"
#include "operator_test_utils.hpp"
#include "scan/test_utils.hpp"
#include "utils/cudf_column_builders.hpp"
#include "utils/data_utils.hpp"
#include "utils/utils.hpp"

#include <cudf/dictionary/encode.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>

#include <rmm/cuda_stream.hpp>

#include <cucascade/memory/memory_space.hpp>

#include <map>
#include <set>

using namespace sirius;
using namespace cucascade;
using namespace cucascade::memory;
using namespace sirius::op;

namespace {

memory_space* get_shared_mem_space()
{
  static auto manager = initialize_memory_manager();
  return manager->get_memory_space(Tier::GPU, 0);
}

/**
 * @brief Create a batch with random data in idle state.
 *
 * @return A shared_ptr to the newly created data_batch (idle state, ready for reading).
 */
std::shared_ptr<data_batch> create_batch_with_random_data(
  const int num_rows,
  const std::vector<cudf::data_type>& column_types,
  std::vector<std::optional<std::pair<int, int>>>& ranges,
  memory_space& mem_space)
{
  // Base input batches, make value ranges small so that we have duplicated partition keys
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (!ranges[i].has_value()) { ranges[i] = {0, 4}; }
  }
  auto table = create_cudf_table_with_random_data(
    num_rows, column_types, ranges, cudf::get_default_stream(), mem_space.get_default_allocator());
  return sirius::make_data_batch(std::move(table),
                                 mem_space,
                                 cudf::get_default_stream(),
                                 sirius::telemetry::batch_telemetry_info{});
}

void copy_data_to_host_by_rows(cudf::table_view table, std::vector<std::vector<int64_t>>& h_rows)
{
  std::vector<std::vector<int64_t>> h_cols(table.num_columns());
  for (int c = 0; c < table.num_columns(); ++c) {
    const auto& col = table.column(c);
    switch (col.type().id()) {
      case cudf::type_id::INT32: {
        std::vector<int32_t> h_buf(table.num_rows());
        cudaMemcpy(h_buf.data(),
                   col.data<int32_t>(),
                   sizeof(int32_t) * table.num_rows(),
                   cudaMemcpyDeviceToHost);
        for (auto val : h_buf) {
          h_cols[c].push_back(val);
        }
        break;
      }
      case cudf::type_id::INT64: {
        std::vector<int64_t> h_buf(table.num_rows());
        cudaMemcpy(h_buf.data(),
                   col.data<int64_t>(),
                   sizeof(int64_t) * table.num_rows(),
                   cudaMemcpyDeviceToHost);
        for (auto val : h_buf) {
          h_cols[c].push_back(val);
        }
        break;
      }
      default:
        throw std::runtime_error("Unsupported cudf::data_type in `pull_data_to_host()`: " +
                                 std::to_string(static_cast<int>(col.type().id())));
    }
  }
  for (int r = 0; r < table.num_rows(); ++r) {
    h_rows.emplace_back(table.num_columns());
    auto& row = h_rows.back();
    for (int c = 0; c < table.num_columns(); ++c) {
      row[c] = h_cols[c][r];
    }
  }
}

void validate_hash_partition(data_batch& input_batch,
                             const std::vector<std::shared_ptr<data_batch>>& output_batches,
                             int num_partitions)
{
  cudf::table_view input_table_view = sirius::get_cudf_table_view(input_batch);
  std::vector<cudf::table_view> output_table_views;
  for (const auto& output_batch : output_batches) {
    output_table_views.push_back(sirius::get_cudf_table_view(*output_batch));
  }

  // Check metadata
  REQUIRE(output_batches.size() == static_cast<size_t>(num_partitions));
  int actual_num_rows = 0;
  for (const auto& output_table : output_table_views) {
    actual_num_rows += output_table.num_rows();
    REQUIRE(output_table.num_columns() == input_table_view.num_columns());
    for (int c = 0; c < output_table.num_columns(); ++c) {
      REQUIRE(output_table.column(c).type().id() == input_table_view.column(c).type().id());
    }
  }
  REQUIRE(actual_num_rows == input_table_view.num_rows());

  // Check data
  std::vector<std::vector<int64_t>> h_input_rows;
  copy_data_to_host_by_rows(input_table_view, h_input_rows);
  std::vector<std::vector<std::vector<int64_t>>> h_output_rows(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    copy_data_to_host_by_rows(output_table_views[i], h_output_rows[i]);
  }

  std::multiset<std::vector<int64_t>> output_set;
  for (const auto& partition : h_output_rows) {
    for (const auto& row : partition) {
      REQUIRE(!output_set.contains(row));
    }
    output_set.insert(partition.begin(), partition.end());
  }
  std::multiset<std::vector<int64_t>> input_set(h_input_rows.begin(), h_input_rows.end());
  REQUIRE(input_set == output_set);
}

}  // namespace

TEST_CASE("Hash partition basic", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 100;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

namespace {

using sirius::test::vector_to_cudf_column;
using sirius::test::operator_utils::gpu_type_traits;

/// A batch of [key, row INT64] where key = row / 5, in ascending or descending row order.
template <typename Key = int64_t>
std::shared_ptr<data_batch> make_key_row_batch(int num_rows,
                                               bool descending,
                                               memory_space& mem_space)
{
  std::vector<Key> keys;
  std::vector<int64_t> rows;
  for (int i = 0; i < num_rows; ++i) {
    int const row = descending ? num_rows - 1 - i : i;
    keys.push_back(static_cast<Key>(row / 5));
    rows.push_back(row);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(vector_to_cudf_column<gpu_type_traits<Key>>(keys));
  columns.push_back(vector_to_cudf_column<gpu_type_traits<int64_t>>(rows));
  return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                 mem_space,
                                 cudf::get_default_stream(),
                                 sirius::telemetry::batch_telemetry_info{});
}

/// Partitions @p batch by column 0 and returns, per partition, its rows as [key, row].
std::vector<std::vector<std::vector<int64_t>>> partition_by_key(data_batch& batch,
                                                                int num_partitions,
                                                                memory_space& mem_space,
                                                                bool preserve_input_order = false)
{
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = batch.to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, {0}, num_partitions, cudf::get_default_stream(), mem_space, {}, preserve_input_order);
  }
  validate_hash_partition(batch, output_batches, num_partitions);
  std::vector<std::vector<std::vector<int64_t>>> partitions(num_partitions);
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    copy_data_to_host_by_rows(sirius::get_cudf_table_view(*output_batches[partition_idx]),
                              partitions[partition_idx]);
  }
  return partitions;
}

}  // namespace

TEMPLATE_TEST_CASE("Hash partition keeps the order of a sorted key and places keys consistently",
                   "[operator][hash_partition]",
                   int32_t,
                   int64_t)
{
  auto* mem_space              = get_shared_mem_space();
  constexpr int num_input_rows = 500;
  constexpr int num_partitions = 4;

  // A sorted key with the planner's hint takes the order-preserving path: rows stay in input order
  // within a partition.
  auto sorted_batch =
    make_key_row_batch<TestType>(num_input_rows, /*descending=*/false, *mem_space);
  auto sorted = partition_by_key(*sorted_batch, num_partitions, *mem_space, true);
  std::map<int64_t, int> partition_of_key;
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    auto const& rows = sorted[partition_idx];
    for (std::size_t row_idx = 1; row_idx < rows.size(); ++row_idx) {
      REQUIRE(rows[row_idx - 1][1] < rows[row_idx][1]);
    }
    for (auto const& row : rows) {
      auto const [it, inserted] = partition_of_key.emplace(row[0], partition_idx);
      REQUIRE(it->second == partition_idx);
    }
  }

  // Without the hint, or with a descending key, the plain `cudf::hash_partition` path runs, but
  // each key must land in the same partition as in the order-preserving batch: batches of one
  // input may take different paths.
  auto unhinted = partition_by_key(*sorted_batch, num_partitions, *mem_space);
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    for (auto const& row : unhinted[partition_idx]) {
      REQUIRE(partition_of_key.at(row[0]) == partition_idx);
    }
  }
  auto descending_batch =
    make_key_row_batch<TestType>(num_input_rows, /*descending=*/true, *mem_space);
  auto descending = partition_by_key(*descending_batch, num_partitions, *mem_space);
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    for (auto const& row : descending[partition_idx]) {
      REQUIRE(partition_of_key.at(row[0]) == partition_idx);
    }
  }
}

TEST_CASE("Hash partition of a batch with no rows", "[operator][hash_partition]")
{
  auto* mem_space = get_shared_mem_space();
  auto empty      = make_key_row_batch(0, /*descending=*/false, *mem_space);
  auto partitions = partition_by_key(*empty, 3, *mem_space);
  REQUIRE(partitions.size() == 3);
  for (auto const& rows : partitions) {
    CHECK(rows.empty());
  }
}

TEST_CASE("Direct hash gather matches cuDF buckets after mixed and dictionary key preparation",
          "[operator][hash_partition][partition_memory]")
{
  using sirius::test::operator_utils::copy_column_to_host;
  using sirius::test::operator_utils::copy_validity_to_host;

  auto& space = *get_shared_mem_space();
  rmm::cuda_stream const stream;
  auto const mr = space.get_default_allocator();
  std::vector<std::int32_t> const integer_values{3, 3, 8, 3, 3, 9, 8, 9};
  std::vector<bool> const integer_validity{true, false, true, true, false, true, true, true};
  std::vector<std::string> const string_values{"fox", "owl", "owl", "fox", "owl", "", "fox", ""};
  std::vector<bool> const string_validity{true, true, true, true, false, true, true, true};
  auto integer = sirius::test::make_bulk_column(
    cudf::data_type{cudf::type_id::INT32}, integer_values, integer_validity, stream, mr);
  auto strings = sirius::test::make_bulk_strings(string_values, string_validity, stream, mr);
  auto dictionary =
    cudf::dictionary::encode(strings->view(), cudf::data_type{cudf::type_id::INT32}, stream, mr);
  auto payload = sirius::test::make_bulk_column(cudf::data_type{cudf::type_id::INT32},
                                                std::vector<std::int32_t>{0, 1, 2, 3, 4, 5, 6, 7},
                                                {},
                                                stream,
                                                mr);
  auto wide    = cudf::cast(integer->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
  constexpr int partitions = 5;
  constexpr uint32_t seed  = 1729;
  std::vector<cudf::size_type> const keys{0, 1};
  auto [legacy, offsets] =
    cudf::hash_partition(cudf::table_view({wide->view(), strings->view(), payload->view()}),
                         keys,
                         partitions,
                         cudf::hash_id::HASH_MURMUR3,
                         seed,
                         stream,
                         mr);
  std::vector<cudf::size_type> ranges;
  for (std::size_t i = 1; i < offsets.size(); ++i) {
    ranges.push_back(offsets[i - 1]);
    ranges.push_back(offsets[i]);
  }
  auto const expected = cudf::slice(legacy->get_column(2).view(), ranges, stream);

  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(integer));
  columns.push_back(std::move(dictionary));
  columns.push_back(std::move(payload));
  auto input =
    sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)), space, stream, {});
  auto outputs = gpu_partition_impl::hash_partition(
    input->to_read_only(),
    keys,
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::EMPTY}},
    partitions,
    stream,
    space,
    {},
    seed);
  stream.synchronize();
  REQUIRE(outputs.size() == expected.size());
  for (std::size_t p = 0; p < outputs.size(); ++p) {
    CAPTURE(p);
    auto const output = sirius::get_cudf_table_view(*outputs[p]);
    REQUIRE(output.num_columns() == 3);
    REQUIRE(output.column(0).type().id() == cudf::type_id::INT32);
    REQUIRE(output.column(1).type().id() == cudf::type_id::STRING);
    REQUIRE(output.column(2).type().id() == cudf::type_id::INT32);
    REQUIRE(output.num_rows() == expected[p].size());
    if (output.num_rows() == 0) { continue; }
    auto const row_ids      = copy_column_to_host<std::int32_t>(output.column(2));
    auto const expected_ids = copy_column_to_host<std::int32_t>(expected[p]);
    CHECK(std::multiset(row_ids.begin(), row_ids.end()) ==
          std::multiset(expected_ids.begin(), expected_ids.end()));

    auto const actual_integers         = copy_column_to_host<std::int32_t>(output.column(0));
    auto const actual_integer_validity = copy_validity_to_host(output.column(0));
    auto const actual_string_validity  = copy_validity_to_host(output.column(1));
    auto const strings_view            = cudf::strings_column_view(output.column(1));
    auto const actual_strings          = strings_view.chars_size(stream) == 0
                                           ? std::vector<std::string>(row_ids.size())
                                           : copy_column_to_host<std::string>(output.column(1));
    for (std::size_t i = 0; i < row_ids.size(); ++i) {
      CAPTURE(i);
      REQUIRE(row_ids[i] >= 0);
      auto const id = static_cast<std::size_t>(row_ids[i]);
      REQUIRE(id < integer_values.size());
      CHECK(actual_integer_validity[i] == integer_validity[id]);
      CHECK(actual_string_validity[i] == string_validity[id]);
      if (integer_validity[id]) { CHECK(actual_integers[i] == integer_values[id]); }
      if (string_validity[id]) { CHECK(actual_strings[i] == string_values[id]); }
    }
  }
}

TEST_CASE("Hash partition with invalid input", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 100;
  constexpr size_t num_partitions           = 1;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  {
    auto ro = input_batch->to_read_only();
    REQUIRE_THROWS_AS(
      gpu_partition_impl::hash_partition(
        ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space),
      std::runtime_error);
  }
}

TEST_CASE("Hash partition with empty input", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 0;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Hash partition with all the same partitioning keys", "[operator][hash_partition]")
{
  auto* mem_space                                        = get_shared_mem_space();
  constexpr size_t num_input_rows                        = 100;
  constexpr size_t num_partitions                        = 4;
  std::vector<cudf::data_type> column_types              = {cudf::data_type{cudf::type_id::INT32},
                                                            cudf::data_type{cudf::type_id::INT64},
                                                            cudf::data_type{cudf::type_id::INT32},
                                                            cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx                     = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges = {
    std::optional<std::pair<int, int>>({0, 0}),
    std::optional<std::pair<int, int>>({1, 1}),
    std::nullopt,
    std::nullopt};

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Hash partition with num partitions larger than input size", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 10;
  constexpr size_t num_partitions           = 20;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

namespace {

void validate_evenly_partition(data_batch& input_batch,
                               const std::vector<std::shared_ptr<data_batch>>& output_batches,
                               int num_partitions)
{
  cudf::table_view input_table_view = sirius::get_cudf_table_view(input_batch);
  std::vector<cudf::table_view> output_table_views;
  for (const auto& output_batch : output_batches) {
    output_table_views.push_back(sirius::get_cudf_table_view(*output_batch));
  }

  // Check metadata
  REQUIRE(output_batches.size() == static_cast<size_t>(num_partitions));
  int actual_num_rows = 0;
  std::unordered_map<int, int> partition_num_rows_cnt;
  for (const auto& output_table : output_table_views) {
    ++partition_num_rows_cnt[output_table.num_rows()];
    actual_num_rows += output_table.num_rows();
    REQUIRE(output_table.num_columns() == input_table_view.num_columns());
    for (int c = 0; c < output_table.num_columns(); ++c) {
      REQUIRE(output_table.column(c).type().id() == input_table_view.column(c).type().id());
    }
  }
  REQUIRE(actual_num_rows == input_table_view.num_rows());
  REQUIRE(partition_num_rows_cnt[input_table_view.num_rows() / num_partitions + 1] ==
          input_table_view.num_rows() % num_partitions);
  REQUIRE(partition_num_rows_cnt[input_table_view.num_rows() / num_partitions] ==
          num_partitions - input_table_view.num_rows() % num_partitions);

  // Check data
  std::vector<std::vector<int64_t>> h_input_rows;
  copy_data_to_host_by_rows(input_table_view, h_input_rows);
  std::vector<std::vector<std::vector<int64_t>>> h_output_rows(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    copy_data_to_host_by_rows(output_table_views[i], h_output_rows[i]);
  }

  std::multiset<std::vector<int64_t>> output_set;
  for (const auto& partition : h_output_rows) {
    output_set.insert(partition.begin(), partition.end());
  }
  std::multiset<std::vector<int64_t>> input_set(h_input_rows.begin(), h_input_rows.end());
  REQUIRE(input_set == output_set);
}

}  // namespace

TEST_CASE("Evenly partition basic", "[operator][evenly_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 100;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::evenly_partition(
      ro, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_evenly_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Evenly partition basic with empty input", "[operator][evenly_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 0;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::evenly_partition(
      ro, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_evenly_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Evenly partition basic with num partitions larger than input size",
          "[operator][evenly_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 10;
  constexpr size_t num_partitions           = 20;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::evenly_partition(
      ro, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_evenly_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Hash partition after a partitioning with the same seed leaves buckets empty",
          "[operator][hash_partition]")
{
  // An exchange routes rows to 2 workers; PARTITION then splits one worker's share into 4.
  auto* mem_space                                        = get_shared_mem_space();
  std::vector<cudf::data_type> column_types              = {cudf::data_type{cudf::type_id::INT64},
                                                            cudf::data_type{cudf::type_id::INT32}};
  std::vector<std::optional<std::pair<int, int>>> ranges = {
    std::optional<std::pair<int, int>>({0, 100000}), std::nullopt};
  auto input_batch = create_batch_with_random_data(4000, column_types, ranges, *mem_space);

  auto count_empty_buckets = [&](uint32_t exchange_seed) {
    std::shared_ptr<data_batch> worker_share;
    {
      auto ro      = input_batch->to_read_only();
      worker_share = gpu_partition_impl::hash_partition(
        ro, {0}, {}, 2, cudf::get_default_stream(), *mem_space, {}, exchange_seed)[0];
    }
    auto ro = worker_share->to_read_only();
    auto buckets =
      gpu_partition_impl::hash_partition(ro, {0}, 4, cudf::get_default_stream(), *mem_space);
    validate_hash_partition(*worker_share, buckets, 4);
    int empty = 0;
    for (auto const& bucket : buckets) {
      if (sirius::get_cudf_table_view(*bucket).num_rows() == 0) { ++empty; }
    }
    return empty;
  };

  // Same seed: a worker's rows all share one parity of hash % 2, and hash % 4 keeps that parity, so
  // 2 of the 4 buckets stay empty.
  CHECK(count_empty_buckets(cudf::DEFAULT_HASH_SEED) == 2);
  CHECK(count_empty_buckets(sirius::op::exchange_spec::default_hash_seed) == 0);
}
