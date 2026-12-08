# The packages every test file uses. A helper, not a test file: each test file
# runs on its own after the helpers (`test_groups.jl`), and imports anything
# more it needs itself.

using Test
using TreeAMR
using TreeBSSN
using StaticArrays: SVector
