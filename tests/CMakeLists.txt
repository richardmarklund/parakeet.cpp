set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# UTF-8 helper unit test
set(UTF8_TEST test-common-utf8)
add_executable(${UTF8_TEST} ${UTF8_TEST}.cpp)
target_include_directories(${UTF8_TEST} PRIVATE ../examples)
target_link_libraries(${UTF8_TEST} PRIVATE common)
add_test(NAME ${UTF8_TEST} COMMAND ${UTF8_TEST})
set_tests_properties(${UTF8_TEST} PROPERTIES LABELS "unit")

# Phrase boosting automaton (pure host, no model)
set(PHRASE_BOOST_TEST test-phrase-boost)
add_executable(${PHRASE_BOOST_TEST} ${PHRASE_BOOST_TEST}.cpp ../src/parakeet-phrase-boost.cpp)
target_include_directories(${PHRASE_BOOST_TEST} PRIVATE ../src)
add_test(NAME ${PHRASE_BOOST_TEST} COMMAND ${PHRASE_BOOST_TEST})
set_tests_properties(${PHRASE_BOOST_TEST} PROPERTIES LABELS "unit")

# SentencePiece BPE merging (pure host, no model)
set(BPE_TEST test-bpe)
add_executable(${BPE_TEST} ${BPE_TEST}.cpp)
target_include_directories(${BPE_TEST} PRIVATE ../src)
add_test(NAME ${BPE_TEST} COMMAND ${BPE_TEST})
set_tests_properties(${BPE_TEST} PROPERTIES LABELS "unit")

# CPU barriers, convolution slices and Q4 matrix products, no model required.
add_executable(test-cpu test-cpu.cpp)
target_include_directories(test-cpu PRIVATE ../src)
target_link_libraries(test-cpu PRIVATE ggml)
add_test(NAME test-cpu COMMAND test-cpu)
set_tests_properties(test-cpu PROPERTIES LABELS "unit" TIMEOUT 60)

# VAD test tests VAD in isolation
set(VAD_TEST test-vad)
add_executable(${VAD_TEST} ${VAD_TEST}.cpp)
target_include_directories(${VAD_TEST} PRIVATE ../include ../ggml/include ../examples)
target_link_libraries(${VAD_TEST} PRIVATE parakeet common)
target_compile_definitions(${VAD_TEST} PRIVATE
    VAD_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-silero-v6.2.0-ggml.bin"
    SAMPLE_PATH="${PROJECT_SOURCE_DIR}/samples/jfk.wav")
add_test(NAME ${VAD_TEST} COMMAND ${VAD_TEST})
set_tests_properties(${VAD_TEST} PROPERTIES LABELS "unit")

# Parakeet model loading test
set(PARAKEET_TEST test-parakeet)
add_executable(${PARAKEET_TEST} ${PARAKEET_TEST}.cpp)
target_include_directories(${PARAKEET_TEST} PRIVATE ../include ../ggml/include ../examples)
target_link_libraries(${PARAKEET_TEST} PRIVATE parakeet common)
target_compile_definitions(${PARAKEET_TEST} PRIVATE
    PARAKEET_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-ggml-parakeet-tdt.bin"
    PARAKEET_BAD_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/for-tests-ggml-parakeet-tdt-bad-nfft0.bin"
    SAMPLE_PATH="${PROJECT_SOURCE_DIR}/samples/jfk.wav")
add_test(NAME ${PARAKEET_TEST} COMMAND ${PARAKEET_TEST})
set_tests_properties(${PARAKEET_TEST} PROPERTIES LABELS "parakeet;gh")

# The following parakeet test require a real ggml-parakeet-tdt model to have
# been converted or downloaded:
# $ hf download ggml-org/parakeet-GGUF ggml-parakeet-tdt-0.6b-v3-f32.bin --local-dir models
#
# And also requires more audio samples that are shipped by default. These can
# downloaded by running:
# $ make samples
function(add_parakeet_transcription_test TEST_TARGET TEST_SOURCE SAMPLE_PATH EXPECTED_TRANSCRIPTION_PATH)
    set(TRANSCRIPTION_SIMILARITY_THRESHOLD "1.0")
    if (ARGC GREATER 4)
        set(TRANSCRIPTION_SIMILARITY_THRESHOLD "${ARGV4}")
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCE})
    target_include_directories(${TEST_TARGET} PRIVATE ../include ../ggml/include ../examples)
    target_link_libraries(${TEST_TARGET} PRIVATE parakeet common)
    target_compile_definitions(${TEST_TARGET} PRIVATE
        PARAKEET_MODEL_PATH="${PROJECT_SOURCE_DIR}/models/ggml-parakeet-tdt-0.6b-v3-f32.bin"
        SAMPLE_PATH="${PROJECT_SOURCE_DIR}/${SAMPLE_PATH}"
        EXPECTED_TRANSCRIPTION_PATH="${PROJECT_SOURCE_DIR}/${EXPECTED_TRANSCRIPTION_PATH}"
        TRANSCRIPTION_SIMILARITY_THRESHOLD=${TRANSCRIPTION_SIMILARITY_THRESHOLD})

    add_custom_target(run-${TEST_TARGET}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        DEPENDS ${TEST_TARGET}
        WORKING_DIRECTORY ${PROJECT_BINARY_DIR})
endfunction()

add_parakeet_transcription_test(
    test-parakeet-full-jfk
    test-parakeet-full.cpp
    samples/jfk.wav
    tests/parakeet-expected-jfk-output.txt)

add_parakeet_transcription_test(
    test-parakeet-full-gb1
    test-parakeet-full.cpp
    samples/gb1.wav
    tests/parakeet-expected-gb1-output.txt)

add_parakeet_transcription_test(
    test-parakeet-full-diffusion
    test-parakeet-full.cpp
    samples/diffusion2023-07-03.flac
    tests/parakeet-expected-diffusion-output.txt
    0.95)
