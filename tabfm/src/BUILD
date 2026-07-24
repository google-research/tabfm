load("@rules_python//python:defs.bzl", "py_library", "py_test")

package(default_visibility = ["//tabfm:__subpackages__"])

py_library(
    name = "model_dimensions",
    srcs = ["model_dimensions.py"],
)

py_library(
    name = "classifier_and_regressor",
    srcs = ["classifier_and_regressor.py"],
    visibility = ["//tabfm:__subpackages__"],
    deps = [
        "@pip//absl_py",
        "@pip//flax",
        "@pip//jax",
        "@pip//jaxtyping",
        "@pip//numpy",
        "@pip//pandas",
        "@pip//scikit_learn",
    ],
)

py_test(
    name = "classifier_and_regressor_test",
    srcs = ["classifier_and_regressor_test.py"],
    deps = [
        ":classifier_and_regressor",
        "//tabfm/src/jax:model",
        "@pip//absl_py",
        "@pip//flax",
        "@pip//jax",
        "@pip//numpy",
        "@pip//pandas",
    ],
)

py_test(
    name = "classifier_and_regressor_multidevice_test",
    srcs = ["classifier_and_regressor_multidevice_test.py"],
    deps = [
        ":classifier_and_regressor",
        "//tabfm/src/jax:model",
        "@pip//absl_py",
        "@pip//flax",
        "@pip//jax",
        "@pip//numpy",
    ],
)

py_test(
    name = "checkpoint_revision_test",
    srcs = ["checkpoint_revision_test.py"],
    # Prevent the sibling jax/ package from shadowing the JAX dependency.
    env = {"PYTHONSAFEPATH": "1"},
    deps = [
        "//tabfm/src/jax:tabfm_v1_0_0",
        "//tabfm/src/pytorch:tabfm_v1_0_0",
        "@pip//absl_py",
        "@pip//typeguard",
    ],
)

py_library(
    name = "generation",
    srcs = ["generation.py"],
    visibility = ["//tabfm:__subpackages__"],
    deps = [
        ":classifier_and_regressor",
        "@pip//jaxtyping",
        "@pip//numpy",
        "@pip//pandas",
    ],
)

py_test(
    name = "generation_test",
    srcs = ["generation_test.py"],
    deps = [
        ":generation",
        "//tabfm/src/jax:model",
        "@pip//absl_py",
        "@pip//flax",
        "@pip//jax",
        "@pip//numpy",
        "@pip//pandas",
    ],
)

py_library(
    name = "torch_convert",
    srcs = ["hugging_face/torch_convert.py"],
    deps = [
        "//tabfm/src/jax:model",
        "//tabfm/src/pytorch:model",
        "@pip//numpy",
        "@pip//torch",
        "@pip//flax",
        "@pip//jax",
    ],
)
