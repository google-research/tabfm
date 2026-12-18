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
        "@pip//scipy",
        "@pip//typeguard",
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
    name = "estimator_parameters_test",
    srcs = ["estimator_parameters_test.py"],
    # Prevent the sibling jax/ package from shadowing the JAX dependency.
    env = {"PYTHONSAFEPATH": "1"},
    deps = [
        ":classifier_and_regressor",
        "@pip//absl_py",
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
    name = "tabfm_data_generator",
    srcs = ["tabfm_data_generator.py"],
    visibility = ["//tabfm:__subpackages__"],
    deps = [
        ":classifier_and_regressor",
        ":model_dimensions",
        "@pip//jaxtyping",
        "@pip//numpy",
        "@pip//pandas",
        "@pip//typeguard",
    ],
)

py_test(
    name = "tabfm_data_generator_test",
    srcs = ["tabfm_data_generator_test.py"],
    env = {"PYTHONSAFEPATH": "1"},
    deps = [
        ":tabfm_data_generator",
        "//tabfm/src/jax:model",
        "@pip//absl_py",
        "@pip//flax",
        "@pip//jax",
        "@pip//numpy",
        "@pip//pandas",
    ],
)

py_test(
    name = "tabfm_data_generator_pytorch_test",
    srcs = ["tabfm_data_generator_pytorch_test.py"],
    env = {"PYTHONSAFEPATH": "1"},
    deps = [
        ":tabfm_data_generator",
        "//tabfm/src/pytorch:model",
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
