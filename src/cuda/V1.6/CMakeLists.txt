# V1.6: V1.5's error-bound and special-value stages with a single-kernel fixed-length back end (FLB).

add_library(factz_flb STATIC flb/flb.cu)
add_library(factz::flb ALIAS factz_flb)
target_include_directories(factz_flb PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(factz_flb PUBLIC factz::cuda_options)

add_executable(cpszg_2d_v1_6 cpszg_2d.cu)
add_executable(decpszg_2d_v1_6 decpszg_2d.cu)
target_link_libraries(cpszg_2d_v1_6 PRIVATE factz::cuda_options factz::flb)
target_link_libraries(decpszg_2d_v1_6 PRIVATE factz::cuda_options factz::flb)

set_target_properties(
  factz_flb cpszg_2d_v1_6 decpszg_2d_v1_6
  PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
)

# CPU check of a round trip against the bounds stored in the .flcpsz file.
add_executable(factz_check_flcpsz_2d check_flcpsz_2d.cpp)
target_compile_features(factz_check_flcpsz_2d PRIVATE cxx_std_17)

# Reference for the before/after comparison: V1.5's decoder built with the quantization radius that the
# V1.5 compressor uses (512). The stock decoder hard-codes 4096 and does not round-trip (documented in
# ../V1.5/V1_5_ANALYSIS.md). The V1.5 source file is not modified: a patched copy is generated in the
# build tree. Only available when the V1.5 codec libraries are part of the build.
if(FACTZ_BUILD_CUDA_V1_5)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../V1.5/decpszg_2d.cu" _factz_v15_decoder)
  string(FIND "${_factz_v15_decoder}" "constexpr int kRadius = 4096;" _factz_v15_radius_pos)
  if(_factz_v15_radius_pos EQUAL -1)
    message(FATAL_ERROR "V1.5 decoder no longer defines kRadius = 4096; update the V1.6 reference decoder")
  endif()
  string(
    REPLACE "constexpr int kRadius = 4096;" "constexpr int kRadius = 512;"
    _factz_v15_decoder "${_factz_v15_decoder}"
  )
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/decpszg_2d_v1_5_r512.cu" "${_factz_v15_decoder}")
  add_executable(decpszg_2d_v1_5_r512 "${CMAKE_CURRENT_BINARY_DIR}/decpszg_2d_v1_5_r512.cu")
  target_include_directories(
    decpszg_2d_v1_5_r512
    PRIVATE
      "${PROJECT_SOURCE_DIR}/external/cusz_compat/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/../V1.5"
  )
  target_link_libraries(
    decpszg_2d_v1_5_r512
    PRIVATE
      factz::cuda_options
      factz_optimized_huffman
      factz_ans
      factz::lorenzo
  )
  set_target_properties(
    decpszg_2d_v1_5_r512
    PROPERTIES
      CUDA_SEPARABLE_COMPILATION OFF
      CUDA_RESOLVE_DEVICE_SYMBOLS OFF
  )
endif()

install(TARGETS cpszg_2d_v1_6 decpszg_2d_v1_6 factz_check_flcpsz_2d RUNTIME DESTINATION bin)
