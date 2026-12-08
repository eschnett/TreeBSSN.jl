# The test files and the tier of each ("Tests" in CODE.md, TreeAMR's
# TESTING.md for the rules). Every test file runs on its own after the
# helper files, so any split of them over processes is a correct one: the
# weights below only balance it. The split itself is the shared module's
# (`suite_plan` in TreeAMR's `test/shared/TreeTests.jl`).

# The helper files every test process includes: the packages the tests
# use, and what more than one test file builds on.
const TEST_HELPERS = ["helpers/common.jl", "helpers/evolution_cases.jl",
                      "helpers/exact_derivatives.jl"]

# Every test file in the order a single process runs them, each a
# `testfile`: its seconds at one thread, the first tier that runs it, and
# whether it starts subprocesses of its own. A file in the quick tier may
# still leave testsets to a later tier (`@tier`, `@tier_each`). The
# seconds are each file's alone on the laptop in its quick tier (no forced
# bounds checks, three at a time, 2026-12-08); they need refreshing only
# when the groups come out badly unbalanced.
const TEST_FILES = [testfile("stencils_tests", 6),
                    testfile("pointwise_tests", 93),
                    testfile("evolution_tests", 70),
                    testfile("unified_tests", 54),
                    testfile("convergence_tests", 76),
                    testfile("symmetry_tests", 29),
                    testfile("driver_tests", 115),
                    testfile("kerr_puncture_tests", 5),
                    testfile("type_tests", 16),
                    testfile("threading_tests", 57; spawns=true)]

# A test file that needs a package the test environment does not have: it
# runs where that package is in the environment, and is skipped, by name,
# where it is not. ThreePunctures is unregistered and has no remote, so it
# cannot be a test dependency.
const OPTIONAL_PACKAGES = Dict("kerr_puncture_tests" => "ThreePunctures")

# The cores set aside for the process that runs the thread-independence
# test, where it runs beside the groups: its subprocess of up to four
# threads.
const SPAWNING_CORES = 4

# A group lighter than this is not worth a process of its own, which
# pays the shared compilation again.
const GROUP_SECONDS = 30
