cmake_minimum_required(VERSION 3.20)
project(audiocraft_cpp VERSION 0.1.8 LANGUAGES C CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Put our binaries next to the ggml DLLs so tools run without PATH juggling.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Backend toggles (forwarded to the ggml submodule).
option(AC_CUDA   "Build the GGML CUDA backend"     OFF)
option(AC_VULKAN "Build the GGML Vulkan backend"   OFF)
option(AC_METAL  "Build the GGML Metal backend"    OFF)
option(AC_HIP    "Build the GGML HIP/ROCm backend" OFF)

option(AC_BUILD_TOOLS "Build the CLI tools and tests" ON)

# Model families. Each is one STATIC library from one .cpp plus headers, mirroring how
# sa3.cpp gates its stable-audio-tools family behind SA3_BUILD_SAT. Kept independent of
# AC_BUILD_TOOLS so an embedding application can link a family without building any CLI.
# Both default OFF until their phase lands; see docs/ROADMAP.md.
option(AC_BUILD_MELODYFLOW "Build the MelodyFlow family (DiT + VAE + flow solver)" ON)
option(AC_BUILD_MUSICGEN   "Build the MusicGen family (LM + EnCodec 32kHz)"        ON)

if(AC_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
    # CUDA graphs need Ampere+ (CC >= 8.0). Only force them off when we can PROVE the build
    # targets exclusively pre-Ampere GPUs: every CMAKE_CUDA_ARCHITECTURES entry is a plain
    # number < 80. Any non-numeric token (native/all/all-major) means unknown at configure
    # time, so we leave the ggml default alone.
    if(CMAKE_CUDA_ARCHITECTURES)
        set(_ac_all_pre_ampere ON)
        set(_ac_any_numeric OFF)
        foreach(_arch ${CMAKE_CUDA_ARCHITECTURES})
            string(REGEX REPLACE "-(real|virtual)$" "" _arch_num "${_arch}")
            if(_arch_num MATCHES "^[0-9]+$")
                set(_ac_any_numeric ON)
                if(_arch_num GREATER_EQUAL 80)
                    set(_ac_all_pre_ampere OFF)
                    break()
                endif()
            else()
                set(_ac_all_pre_ampere OFF)
                break()
            endif()
        endforeach()
        if(_ac_any_numeric AND _ac_all_pre_ampere)
            set(GGML_CUDA_GRAPHS OFF CACHE BOOL "" FORCE)
            message(STATUS "AC_CUDA: CMAKE_CUDA_ARCHITECTURES=${CMAKE_CUDA_ARCHITECTURES} is all pre-Ampere; forcing GGML_CUDA_GRAPHS=OFF")
        endif()
    endif()
endif()
if(AC_VULKAN)
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
endif()
if(AC_METAL)
    set(GGML_METAL ON CACHE BOOL "" FORCE)
endif()
if(AC_HIP)
    set(GGML_HIP ON CACHE BOOL "" FORCE)
endif()

# audiocraft.cpp pins an exact revision of the shared betweentwomidnights/ggml fork -- the same
# pin sa3.cpp uses, so the two repos stay trivially comparable. See docs/GGML_FORK.md.
# Fresh checkouts not cloned with --recurse-submodules have an empty ggml/; initialize it here so
# clean configure runs do not depend on out-of-tree copies.
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    find_package(Git QUIET)
    if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
        message(STATUS "Initializing ggml submodule")
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" submodule update --init --recursive ggml
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
    endif()
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
        message(FATAL_ERROR
            "ggml checkout is missing. Run `git submodule update --init --recursive ggml` "
            "from ${CMAKE_CURRENT_SOURCE_DIR} and reconfigure.")
    endif()
endif()

# Existing clones can retain an older submodule checkout after a parent-repository update.
# Detect it without modifying the checkout: a maintainer may have deliberate local ggml work.
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git" AND
   EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD:ggml
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE AC_GGML_PIN_RESULT OUTPUT_VARIABLE AC_GGML_PIN
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C ggml rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE AC_GGML_HEAD_RESULT OUTPUT_VARIABLE AC_GGML_HEAD
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(AC_GGML_PIN_RESULT EQUAL 0 AND AC_GGML_HEAD_RESULT EQUAL 0 AND
       NOT AC_GGML_PIN STREQUAL AC_GGML_HEAD)
        message(WARNING
            "ggml is checked out at ${AC_GGML_HEAD}, but this audiocraft.cpp revision pins "
            "${AC_GGML_PIN}. Run `git submodule sync --recursive` then "
            "`git submodule update --init --recursive`. Local ggml work was not modified.")
    endif()
endif()
# ggml's asserts put __FILE__ in the binary: a path from the repository's root, not from the build machine's home folder.
# MSVC has no documented option for this.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT MSVC)
    foreach(_language C CXX OBJC OBJCXX)
        add_compile_options("$<$<COMPILE_LANGUAGE:${_language}>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>")
    endforeach()
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=>")
endif()
add_subdirectory(ggml)

# src/ is header-driven; families add their own STATIC libraries below.
add_library(ac INTERFACE)
target_compile_definitions(ac INTERFACE AC_VERSION="${PROJECT_VERSION}")
add_library(ac_json STATIC vendor/yyjson/yyjson.c)
target_include_directories(ac_json PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)
target_include_directories(ac INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(ac INTERFACE ggml)

if(AC_BUILD_MELODYFLOW)
    add_library(ac_melodyflow STATIC src/mf/pipeline.cpp)
    target_link_libraries(ac_melodyflow PUBLIC ac)
endif()

if(AC_BUILD_MUSICGEN)
    add_library(ac_musicgen STATIC src/mg/pipeline.cpp)
    target_link_libraries(ac_musicgen PUBLIC ac)
endif()

# --- tools -----------------------------------------------------------------
if(AC_BUILD_TOOLS)
    add_executable(ac-textenc tools/ac-textenc.cpp)
    target_link_libraries(ac-textenc PRIVATE ac)

    add_executable(ac-tokenize tools/ac-tokenize.cpp)
    target_link_libraries(ac-tokenize PRIVATE ac)

    add_executable(ac-vae tools/ac-vae.cpp)
    target_link_libraries(ac-vae PRIVATE ac)

    add_executable(ac-dit tools/ac-dit.cpp)
    target_link_libraries(ac-dit PRIVATE ac)

    add_executable(ac-encodec tools/ac-encodec.cpp)
    target_link_libraries(ac-encodec PRIVATE ac)

    add_executable(ac-quantize tools/ac-quantize.cpp)
    target_link_libraries(ac-quantize PRIVATE ac)

    if(AC_BUILD_MELODYFLOW)
        add_executable(mf-train tools/mf-train.cpp)
        target_link_libraries(mf-train PRIVATE ac_melodyflow)
        target_link_libraries(mf-train PRIVATE ac_json)
        add_executable(mf-edit-cache tools/mf-edit-cache.cpp)
        target_link_libraries(mf-edit-cache PRIVATE ac_melodyflow)

        add_executable(mf-edit tools/mf-edit.cpp)
        target_link_libraries(mf-edit PRIVATE ac_melodyflow)
        target_link_libraries(mf-edit PRIVATE ac_json)
    endif()

    if(AC_BUILD_MUSICGEN)
        add_executable(mg-generate tools/mg-generate.cpp)
        target_link_libraries(mg-generate PRIVATE ac_musicgen)
        target_link_libraries(mg-generate PRIVATE ac_json)
        add_executable(mg-train tools/mg-train.cpp)
        target_link_libraries(mg-train PRIVATE ac_musicgen ac_json)
    endif()

    # --- the two HTTP services -------------------------------------------------------
    # Vendored cpp-httplib (split implementation) and yyjson (C), warnings off: they are
    # third-party sources and their noise would drown ours.
    find_package(Threads REQUIRED)
    function(ac_add_server target source family)
        add_executable(${target} ${source} vendor/cpp-httplib/httplib.cpp)
        target_link_libraries(${target} PRIVATE ${family} ac_json Threads::Threads)
        target_include_directories(${target} PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/vendor/cpp-httplib
            ${CMAKE_CURRENT_SOURCE_DIR}/vendor/yyjson)
        if(MSVC)
            set_source_files_properties(vendor/yyjson/yyjson.c vendor/cpp-httplib/httplib.cpp
                                        PROPERTIES COMPILE_FLAGS /w)
        else()
            set_source_files_properties(vendor/yyjson/yyjson.c vendor/cpp-httplib/httplib.cpp
                                        PROPERTIES COMPILE_FLAGS -w)
        endif()
    endfunction()

    if(AC_BUILD_MELODYFLOW)
        ac_add_server(melodyflow-server tools/melodyflow-server.cpp ac_melodyflow)
    endif()
    if(AC_BUILD_MUSICGEN)
        ac_add_server(musicgen-server tools/musicgen-server.cpp ac_musicgen)
    endif()
endif()

# --- tests -----------------------------------------------------------------
if(BUILD_TESTING AND AC_BUILD_TOOLS)
    add_executable(device_selection_test tests/device_selection_test.cpp)
    target_link_libraries(device_selection_test PRIVATE ac)
    add_test(NAME device_selection COMMAND device_selection_test)
    set_tests_properties(device_selection PROPERTIES LABELS "non-gpu;shared")
    add_executable(prompt_file_test tests/prompt_file_test.cpp)
    target_link_libraries(prompt_file_test PRIVATE ac)
    add_test(NAME prompt_file COMMAND prompt_file_test)
    set_tests_properties(prompt_file PROPERTIES LABELS "non-gpu;shared;tooling")
    if(AC_BUILD_MUSICGEN)
        add_executable(mg_train_parity_probe tests/mg_train_parity_probe.cpp)
        target_link_libraries(mg_train_parity_probe PRIVATE ac_musicgen)
    endif()
    if(AC_BUILD_MELODYFLOW)
        add_executable(mf_lora_test tests/mf_lora_test.cpp)
        target_link_libraries(mf_lora_test PRIVATE ac_melodyflow)
        add_executable(mf_train_parity_probe tests/mf_train_parity_probe.cpp)
        target_link_libraries(mf_train_parity_probe PRIVATE ac_melodyflow)
        add_test(NAME mf_lora COMMAND mf_lora_test)
        set_tests_properties(mf_lora PROPERTIES LABELS "melodyflow;training")
    endif()
    if(AC_BUILD_MELODYFLOW)
        add_executable(dit_precision_test tests/dit_precision_test.cpp)
        target_link_libraries(dit_precision_test PRIVATE ac_melodyflow)
        add_test(NAME dit_precision COMMAND dit_precision_test)
        set_tests_properties(dit_precision PROPERTIES LABELS "non-gpu;melodyflow")
    endif()
    # Prefer the repo venv: the converter tests need gguf/numpy/safetensors, which a bare
    # system interpreter usually lacks (they would silently skip instead of running).
    if(WIN32)
        set(_ac_venv_python "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe")
    else()
        set(_ac_venv_python "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
    endif()
    if(EXISTS "${_ac_venv_python}")
        set(AC_PYTHON "${_ac_venv_python}")
    else()
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            set(AC_PYTHON "${Python3_EXECUTABLE}")
        endif()
    endif()

    add_executable(shared_headers_test tests/shared_headers_test.cpp)
    target_link_libraries(shared_headers_test PRIVATE ac)
    add_test(NAME shared_headers COMMAND shared_headers_test)
    set_tests_properties(shared_headers PROPERTIES LABELS "non-gpu;shared")

    add_executable(lstm_test tests/lstm_test.cpp)
    target_link_libraries(lstm_test PRIVATE ac)
    add_test(NAME lstm COMMAND lstm_test)
    set_tests_properties(lstm PROPERTIES LABELS "non-gpu;shared")

    add_executable(train_controls_test tests/train_controls_test.cpp)
    target_link_libraries(train_controls_test PRIVATE ac)
    add_test(NAME train_controls COMMAND train_controls_test)
    set_tests_properties(train_controls PROPERTIES LABELS "non-gpu;shared;training")

    add_executable(graph_reuse_test tests/graph_reuse_test.cpp)
    target_link_libraries(graph_reuse_test PRIVATE ac)
    add_test(NAME graph_reuse COMMAND graph_reuse_test)
    set_tests_properties(graph_reuse PROPERTIES LABELS "non-gpu;shared")

    add_executable(kv_attention_test tests/kv_attention_test.cpp)
    target_link_libraries(kv_attention_test PRIVATE ac)
    add_test(NAME kv_attention COMMAND kv_attention_test)
    set_tests_properties(kv_attention PROPERTIES LABELS "musicgen")

    add_executable(solver_test tests/solver_test.cpp)
    target_link_libraries(solver_test PRIVATE ac)
    add_test(NAME solver COMMAND solver_test)
    set_tests_properties(solver PROPERTIES LABELS "non-gpu;melodyflow")

    add_executable(pattern_test tests/pattern_test.cpp)
    target_link_libraries(pattern_test PRIVATE ac)
    add_test(NAME pattern COMMAND pattern_test)
    set_tests_properties(pattern PROPERTIES LABELS "non-gpu;musicgen")

    add_executable(serve_test tests/serve_test.cpp)
    target_link_libraries(serve_test PRIVATE ac)
    add_test(NAME serve COMMAND serve_test)
    set_tests_properties(serve PROPERTIES LABELS "non-gpu;shared")

    add_executable(codec_test tests/codec_test.cpp)
    target_link_libraries(codec_test PRIVATE ac)
    add_test(NAME codec COMMAND codec_test)
    set_tests_properties(codec PROPERTIES LABELS "non-gpu;musicgen")

    add_executable(sampling_test tests/sampling_test.cpp)
    target_link_libraries(sampling_test PRIVATE ac)
    add_test(NAME sampling COMMAND sampling_test)
    set_tests_properties(sampling PROPERTIES LABELS "non-gpu;musicgen")

    add_executable(conditioner_test tests/conditioner_test.cpp)
    target_link_libraries(conditioner_test PRIVATE ac)
    add_test(NAME conditioner COMMAND conditioner_test)
    set_tests_properties(conditioner PROPERTIES LABELS "non-gpu;shared;musicgen")

    add_executable(dit_skip_test tests/dit_skip_test.cpp)
    target_link_libraries(dit_skip_test PRIVATE ac)
    add_test(NAME dit_skip COMMAND dit_skip_test)
    set_tests_properties(dit_skip PROPERTIES LABELS "non-gpu;melodyflow")

    add_executable(seanet_shape_test tests/seanet_shape_test.cpp)
    target_link_libraries(seanet_shape_test PRIVATE ac)
    add_test(NAME seanet_shape COMMAND seanet_shape_test)
    set_tests_properties(seanet_shape PROPERTIES LABELS "non-gpu;melodyflow")

    add_executable(t5_bucket_test tests/t5_bucket_test.cpp)
    target_link_libraries(t5_bucket_test PRIVATE ac)
    add_test(NAME t5_bucket COMMAND t5_bucket_test)
    set_tests_properties(t5_bucket PROPERTIES LABELS "non-gpu;shared")

    if(AC_PYTHON)
        if(AC_BUILD_MUSICGEN AND AC_BUILD_MELODYFLOW)
            add_test(NAME runtime_probe COMMAND ${AC_PYTHON}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/runtime_probe_test.py ${PROJECT_VERSION}
                $<TARGET_FILE:musicgen-server> $<TARGET_FILE:melodyflow-server>)
            set_tests_properties(runtime_probe PROPERTIES LABELS "non-gpu;shared;tooling")
        endif()
        add_test(NAME train_cache_windows
                 COMMAND ${AC_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/train_cache_windows_test.py)
        set_tests_properties(train_cache_windows PROPERTIES LABELS "non-gpu;shared;training;tooling")
        if(AC_BUILD_MUSICGEN)
            add_test(NAME mg_train_cli
                     COMMAND ${AC_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mg_train_cli_test.py $<TARGET_FILE:mg-train>)
            set_tests_properties(mg_train_cli PROPERTIES LABELS "non-gpu;musicgen;training;tooling"
                ENVIRONMENT "AC_THREADS=1")
        endif()
        if(AC_BUILD_MELODYFLOW)
            add_test(NAME mf_train_cli
                     COMMAND ${AC_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/mf_train_cli_test.py $<TARGET_FILE:mf-train> $<TARGET_FILE:mf-edit-cache>)
            set_tests_properties(mf_train_cli PROPERTIES LABELS "non-gpu;melodyflow;training;tooling"
                ENVIRONMENT "AC_THREADS=1")
        endif()
        add_test(NAME t5_converter
                 COMMAND ${AC_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/t5_converter_test.py)
        set_tests_properties(t5_converter PROPERTIES LABELS "non-gpu;tooling")

        add_test(NAME seanet_converter
                 COMMAND ${AC_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/tests/seanet_converter_test.py)
        set_tests_properties(seanet_converter PROPERTIES LABELS "non-gpu;tooling;melodyflow")
    endif()
endif()
