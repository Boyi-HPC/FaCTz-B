add_executable(cpszg_2d_v1_5 cpszg_2d.cu)
add_executable(decpszg_2d_v1_5 decpszg_2d.cu)

target_include_directories(
  cpszg_2d_v1_5
  PRIVATE
    "${PROJECT_SOURCE_DIR}/external/cusz_compat/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(
  decpszg_2d_v1_5
  PRIVATE
    "${PROJECT_SOURCE_DIR}/external/cusz_compat/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(
  cpszg_2d_v1_5
  PRIVATE
    factz::cuda_options
    factz_optimized_huffman
    factz_ans
    factz::lorenzo
    FTK::libftk
)

target_link_libraries(
  decpszg_2d_v1_5
  PRIVATE
    factz::cuda_options
    factz_optimized_huffman
    factz_ans
    factz::lorenzo
)

set_target_properties(
  cpszg_2d_v1_5 decpszg_2d_v1_5
  PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

install(TARGETS cpszg_2d_v1_5 decpszg_2d_v1_5 RUNTIME DESTINATION bin)

# Radius-4096 configuration (the radius of the FaCTz paper's worked example). Same sources as above,
# built with a quantization radius of 4096 in the compressor and the decoder, ANS codes centred at 4096,
# and 8192-symbol Huffman codebooks on every encode path. Files of cpszg_2d_v1_5_r4096 carry the radius
# tag 12 (= log2 4096, bits 8..15 of the header's lorenzo_variant, see ../cucpsz_2d_format.hpp) and must be
# decoded by decpszg_2d_v1_5_r4096, which accepts only that tag; every other decoder refuses them, and
# decpszg_2d_v1_5_r4096 refuses the untagged files of the default radius-512 targets. The targets above,
# their (untagged) files, and the shared libraries factz_optimized_huffman / factz_ans are unchanged.
set(FACTZ_V15_R4096_RADIUS 4096)
math(EXPR FACTZ_V15_R4096_BKLEN "2 * ${FACTZ_V15_R4096_RADIUS}")

add_library(factz_optimized_huffman_r4096 STATIC "${CMAKE_CURRENT_SOURCE_DIR}/../gpu_huffman_bridge.cu")
target_include_directories(factz_optimized_huffman_r4096 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_definitions(
  factz_optimized_huffman_r4096
  PRIVATE FACTZ_HF_TIMED_U2_BKLEN=${FACTZ_V15_R4096_BKLEN}
)
target_link_libraries(
  factz_optimized_huffman_r4096
  PUBLIC
    factz::cuda_options
    PHF::phf_cu
    psz_cu_core
)

add_library(factz_ans_r4096 STATIC "${CMAKE_CURRENT_SOURCE_DIR}/../gpu_ans_bridge.cu")
target_include_directories(factz_ans_r4096 PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/..")
target_compile_definitions(factz_ans_r4096 PRIVATE FACTZ_ANS_QUANT_RADIUS=${FACTZ_V15_R4096_RADIUS})
target_link_libraries(
  factz_ans_r4096
  PUBLIC
    factz::cuda_options
    nvcomp::nvcomp
)

add_executable(cpszg_2d_v1_5_r4096 cpszg_2d.cu)
add_executable(decpszg_2d_v1_5_r4096 decpszg_2d.cu)
target_compile_definitions(cpszg_2d_v1_5_r4096 PRIVATE FACTZ_V15_QUANT_RADIUS=${FACTZ_V15_R4096_RADIUS})
target_compile_definitions(decpszg_2d_v1_5_r4096 PRIVATE FACTZ_V15_DECODER_RADIUS=${FACTZ_V15_R4096_RADIUS})

target_include_directories(
  cpszg_2d_v1_5_r4096
  PRIVATE
    "${PROJECT_SOURCE_DIR}/external/cusz_compat/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(
  decpszg_2d_v1_5_r4096
  PRIVATE
    "${PROJECT_SOURCE_DIR}/external/cusz_compat/include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(
  cpszg_2d_v1_5_r4096
  PRIVATE
    factz::cuda_options
    factz_optimized_huffman_r4096
    factz_ans_r4096
    factz::lorenzo
    FTK::libftk
)

target_link_libraries(
  decpszg_2d_v1_5_r4096
  PRIVATE
    factz::cuda_options
    factz_optimized_huffman_r4096
    factz_ans_r4096
    factz::lorenzo
)

set_target_properties(
  factz_optimized_huffman_r4096 factz_ans_r4096 cpszg_2d_v1_5_r4096 decpszg_2d_v1_5_r4096
  PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

install(TARGETS cpszg_2d_v1_5_r4096 decpszg_2d_v1_5_r4096 RUNTIME DESTINATION bin)
