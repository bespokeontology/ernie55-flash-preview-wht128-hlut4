# Pure-C++17 / gfx906 HIP / Blackhole C++20 TT-Metalium Build System
# Model: baidu/ERNIE-5.5-Flash (280B-A14B, 1M context, 100% uniform WHT128-HLUT4, 0 B CPU DDR4)
# Zero Python anywhere.

CXX      ?= g++
HIPCC    ?= /opt/rocm/bin/hipcc
GCC_DIR  ?= /usr/lib/gcc/x86_64-linux-gnu/11

PREFIX_MAP := -ffile-prefix-map=$(CURDIR)=. -fmacro-prefix-map=$(CURDIR)=.
HARDEN_LD := -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack
CXXFLAGS := -std=c++17 -O3 -march=native -fPIE -fopenmp -pthread -Wall -Wextra -Werror -Wno-unused-parameter $(PREFIX_MAP)
HIPFLAGS := --gcc-install-dir=$(GCC_DIR) -fPIC -std=c++17 -O3 --offload-arch=gfx906 -fno-gpu-rdc \
            -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-command-line-argument $(PREFIX_MAP)
ROCM_INC := -I/opt/rocm/include -Isrc -Imi50 -Ip150 -Itools/stage15
ROCM_LIB := $(HARDEN_LD) -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -lpcre2-8 -fopenmp -pthread -lrt

BUILD := build
BIN   := bin

CORE_OBJS := $(BUILD)/ernie55_hlut4_kernels.o \
             $(BUILD)/ernie55_core_kernels.o \
             $(BUILD)/ernie55_tokenizer.o \
             $(BUILD)/ernie55_runtime.o

BINS := $(BIN)/ernie55_fe \
        $(BIN)/ernie55_build_weights \
        $(BIN)/ernie55_build_weights_gpu \
        $(BIN)/ernie55_build_cal_corpus \
        $(BIN)/ernie55_swap_checkpoint \
        $(BIN)/ernie55_verify_unit \
        $(BIN)/ernie55_verify_gates \
        $(BIN)/ernie55_gate3_live \
        $(BIN)/ernie55_gate6_campaign \
        $(BIN)/ernie55_chart_gen \
        $(BIN)/ernie55_sanitize_verifier \
        $(BIN)/ernie55_sanitize_session \
        $(BIN)/ernie55_session_to_md \
        $(BIN)/ernie55_kvblk_verify \
        $(BIN)/ernie55_wave10_xray_verify \
        $(BIN)/ernie55_pcie_dma_gate \
        $(BIN)/bench_single_layer_gfx906 \
        $(BIN)/ernie55_hf_pull

.PHONY: all p150 audit-gfx906 verify-unit clean

all: $(BINS)

$(BUILD) $(BIN):
	@mkdir -p $(BUILD) $(BIN)

$(BUILD)/ernie55_tokenizer.o: src/ernie55_tokenizer.cpp src/ernie55_tokenizer.hpp src/ernie55_json.hpp tools/stage15/stage1_cylinder_parallel_bpe_hook.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -Isrc -Itools/stage15 -c $< -o $@

$(BUILD)/ernie55_hlut4_kernels.o: mi50/ernie55_hlut4_kernels.hip mi50/ernie55_hlut4_kernels.hpp src/ernie55_hlut4_pack.hpp src/ernie55_config.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -c $< -o $@

$(BUILD)/ernie55_core_kernels.o: mi50/ernie55_core_kernels.hip mi50/ernie55_core_kernels.hpp src/ernie55_config.hpp | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 -c $< -o $@

$(BUILD)/ernie55_runtime.o: mi50/ernie55_runtime.cpp mi50/ernie55_runtime.hpp mi50/ernie55_core_kernels.hpp mi50/ernie55_hlut4_kernels.hpp mi50/ernie55_kvblk_cache.hpp src/ernie55_config.hpp src/ernie55_dspark.hpp src/ernie55_hlut4_pack.hpp src/ernie55_tokenizer.hpp p150/ernie55_p150_shm.hpp src/ernie55_ngram_lookahead.hpp src/ernie55_tree_spec.hpp src/ernie55_weights_shm.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -c $< -o $@

$(BIN)/ernie55_fe: mi50/ernie55_fe.cpp src/ernie55_chat_prefix_cache.hpp src/ernie55_stage1_ingest.hpp tools/stage15/stage1_kolmogorov_omp_mmap_ingest.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) -Itools/stage15 $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/ernie55_build_weights: tools/ernie55_build_weights.cpp $(BUILD)/ernie55_tokenizer.o src/ernie55_config.hpp src/ernie55_hlut4_pack.hpp src/ernie55_range_stream.hpp src/ernie55_safetensors_writer.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/ernie55_tokenizer.o -lpcre2-8 -fopenmp -pthread -o $@

$(BIN)/ernie55_build_weights_gpu: tools/ernie55_build_weights_gpu.cpp $(BUILD)/ernie55_hlut4_kernels.o $(BUILD)/ernie55_core_kernels.o src/ernie55_config.hpp src/ernie55_hlut4_pack.hpp src/ernie55_range_stream.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(BUILD)/ernie55_hlut4_kernels.o $(BUILD)/ernie55_core_kernels.o -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -fopenmp -pthread -o $@

$(BIN)/ernie55_build_cal_corpus: tools/ernie55_build_cal_corpus.cpp $(BUILD)/ernie55_tokenizer.o src/ernie55_config.hpp src/ernie55_hlut4_pack.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/ernie55_tokenizer.o -lpcre2-8 -fopenmp -pthread -o $@

$(BIN)/ernie55_swap_checkpoint: tools/ernie55_swap_checkpoint.cpp $(BUILD)/ernie55_tokenizer.o src/ernie55_config.hpp src/ernie55_dspark.hpp src/ernie55_range_stream.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/ernie55_tokenizer.o -lpcre2-8 -fopenmp -pthread -o $@

$(BIN)/ernie55_verify_unit: tools/ernie55_verify_unit.cpp $(BUILD)/ernie55_tokenizer.o $(BUILD)/ernie55_hlut4_kernels.o $(BUILD)/ernie55_core_kernels.o mi50/ernie55_kvblk_cache.hpp p150/ernie55_p150_spec.hpp src/ernie55_chat_prefix_cache.hpp src/ernie55_ngram_lookahead.hpp src/ernie55_tree_spec.hpp src/ernie55_weights_shm.hpp src/ernie55_config.hpp src/ernie55_dspark.hpp src/ernie55_hlut4_pack.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(BUILD)/ernie55_tokenizer.o $(BUILD)/ernie55_hlut4_kernels.o $(BUILD)/ernie55_core_kernels.o -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -lpcre2-8 -fopenmp -pthread -o $@

$(BIN)/ernie55_verify_gates: tools/ernie55_verify_gates.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(CORE_OBJS) $(ROCM_LIB) -o $@

$(BIN)/ernie55_gate3_live: tools/ernie55_gate3_live.cpp $(BUILD)/ernie55_tokenizer.o src/ernie55_json.hpp src/ernie55_tokenizer.hpp src/ernie55_tree_spec.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< $(BUILD)/ernie55_tokenizer.o -lpcre2-8 -fopenmp -pthread -o $@

$(BIN)/ernie55_gate6_campaign: tools/ernie55_gate6_campaign.cpp src/ernie55_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/ernie55_chart_gen: tools/ernie55_chart_gen.cpp src/ernie55_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/ernie55_sanitize_verifier: tools/ernie55_sanitize_verifier.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN)/ernie55_sanitize_session: tools/ernie55_sanitize_session.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN)/ernie55_session_to_md: tools/ernie55_session_to_md.cpp src/ernie55_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BIN)/ernie55_kvblk_verify: tools/ernie55_kvblk_verify.cpp $(BUILD)/ernie55_core_kernels.o mi50/ernie55_kvblk_cache.hpp src/ernie55_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(BUILD)/ernie55_core_kernels.o -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -fopenmp -pthread -o $@

$(BIN)/ernie55_wave10_xray_verify: tools/ernie55_wave10_xray_verify.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BIN)/ernie55_pcie_dma_gate: tools/ernie55_pcie_dma_gate.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -pthread -o $@

$(BIN)/bench_single_layer_gfx906: tools/bench_single_layer_gfx906.cpp $(BUILD)/ernie55_hlut4_kernels.o $(BUILD)/ernie55_core_kernels.o src/ernie55_config.hpp src/ernie55_hlut4_pack.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -D__HIP_PLATFORM_AMD__ $(ROCM_INC) $< $(BUILD)/ernie55_hlut4_kernels.o $(BUILD)/ernie55_core_kernels.o -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lrocblas -fopenmp -pthread -o $@

$(BIN)/ernie55_hf_pull: tools/ernie55_hf_pull.cpp src/ernie55_json.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

# Stage-9: full RELRO + non-exec stack for the llvm-20 clang++ p150 workers.
P150_HARDEN_LDFLAGS := -Wl,-z,relro,-z,now -Wl,-z,noexecstack

p150:
	P150_HARDEN_LDFLAGS="$(P150_HARDEN_LDFLAGS)" bash p150/build.sh p150_ernie55_worker

audit-gfx906: | $(BUILD)
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 --cuda-device-only -S mi50/ernie55_hlut4_kernels.hip -o $(BUILD)/ernie55_hlut4_kernels.s
	$(HIPCC) $(HIPFLAGS) -Isrc -Imi50 --cuda-device-only -S mi50/ernie55_core_kernels.hip -o $(BUILD)/ernie55_core_kernels.s
	@for f in $(BUILD)/ernie55_hlut4_kernels.s $(BUILD)/ernie55_core_kernels.s; do \
	  echo "=== ISA AUDIT $$f ==="; \
	  k=$$(grep -c '\.amdhsa_kernel' "$$f"); \
	  sc=$$(grep -E 'ScratchSize:|private_segment_fixed_size' "$$f" | grep -v -E '[: ]0$$' | wc -l); \
	  sp=$$(grep -E 'scratch_load|scratch_store' "$$f" | wc -l); \
	  tr=$$(grep -E 'v_sin_f32|v_cos_f32' "$$f" | wc -l); \
	  sl=$$(grep -E '\bslc\b' "$$f" | wc -l); \
	  fd=$$(grep -c 'v_dot2_f32_f16' "$$f" || true); \
	  echo "  kernels=$$k scratch>0=$$sc spills=$$sp trig=$$tr slc=$$sl fdot2=$$fd"; \
	  (test "$$sc" -eq 0 && test "$$sp" -eq 0 && test "$$tr" -eq 0 && test "$$sl" -eq 0) || exit 1; \
	done
	@test $$(find . -name '*.py' | wc -l) -eq 0
	@echo "=== GFX906 ISA AUDIT & ZERO-PYTHON CHECK PASSED 100% ==="

verify-unit: $(BIN)/ernie55_verify_unit
	./$(BIN)/ernie55_verify_unit

clean:
	rm -rf $(BUILD)/*.o $(BUILD)/*.s $(BINS)

# ============================================================================
# Unified ISO/IEC 27001:2022, ISO/IEC 42001:2023, IEC 62304 4-SOUP,
# Hash-Only NIST FIPS 205 (SLH-DSA), Kolmogorov-Cramer-Dumitrescu &
# Stage-14 California Statutory + 22-Standard ISO/FDA/NIST Conformity Gate
# ============================================================================
ISO_CXX      ?= g++
ISO_CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -Werror -fPIE -pie -Wl,-z,relro,-z,now -Wl,-z,noexecstack -ffile-prefix-map="$(CURDIR)"=.
ISO_PACK_DIR := iso-audit-pack
ISO_REC_DIR  := $(ISO_PACK_DIR)/receipts
ISO_ART_DIR  := $(ISO_PACK_DIR)/artifacts
DAEMON_ELFS  ?= --elf bin/iso_evidence_verifier --elf bin/kolmogorov_dumitrescu_metrology_verifier --elf bin/iso_conformance_pdf --elf bin/california_statutory_verifier

.PHONY: iso-tools california-audit iso-evidence iso-clean

bin/california_statutory_verifier: tools/california_statutory_verifier.cpp
	@mkdir -p bin
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/california_statutory_verifier.cpp -o bin/california_statutory_verifier

iso-tools: bin/california_statutory_verifier
	@mkdir -p bin $(ISO_REC_DIR) $(ISO_ART_DIR)
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_evidence_verifier.cpp -o bin/iso_evidence_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/kolmogorov_dumitrescu_metrology_verifier.cpp -o bin/kolmogorov_dumitrescu_metrology_verifier
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_conformance_pdf.cpp -o bin/iso_conformance_pdf
	$(ISO_CXX) $(ISO_CXXFLAGS) tools/iso_svg_plates.cpp -o bin/iso_svg_plates

california-audit: bin/california_statutory_verifier
	@mkdir -p $(ISO_REC_DIR)
	./bin/california_statutory_verifier \
		--doc $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--iso-receipt $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--json $(ISO_REC_DIR)/california_statutory_conformity_receipt.json

iso-evidence: iso-tools
	@BIND_ARG=""; \
	if [ -f "$(ISO_REC_DIR)/locked_silicon_binding.json" ]; then \
		BIND_ARG="--binding-file $(ISO_REC_DIR)/locked_silicon_binding.json"; \
	fi; \
	./bin/kolmogorov_dumitrescu_metrology_verifier --self-test $$BIND_ARG \
		--json $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json
	./bin/iso_conformance_pdf --self-test --pages 4 --verify-zero-pii \
		--out $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf
	./bin/iso_svg_plates --out-dir $(ISO_ART_DIR)
	@for svg in $(ISO_ART_DIR)/*.svg; do \
		[ -f "$$svg" ] || continue; \
		./bin/california_statutory_verifier \
			--stamp-sb942-svg "$$svg" \
			--system "bespoke-ontology-iso-plate" \
			--version "v1.0.3-iso-california" \
			--timestamp "2026-12-09T00:00:00Z"; \
		./bin/california_statutory_verifier --verify-sb942 "$$svg"; \
	done
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	$(MAKE) california-audit
	@EXTRA_HASH=""; \
	for f in \
		$(ISO_REC_DIR)/locked_silicon_binding.json \
		$(ISO_REC_DIR)/production_daemon_elf_audit_receipt.json \
		$(ISO_REC_DIR)/production_daemon_cyclonedx_1_5_sbom.json \
		$(ISO_ART_DIR)/plate_iso_01_zero_egress_boundary.svg \
		$(ISO_ART_DIR)/plate_iso_02_dumitrescu_kolmogorov.svg; do \
		if [ -f "$$f" ]; then EXTRA_HASH="$$EXTRA_HASH --hash-file $$f"; fi; \
	done; \
	./bin/iso_evidence_verifier --self-test \
		$(DAEMON_ELFS) \
		--hash-file $(ISO_REC_DIR)/kolmogorov_dumitrescu_metrology_receipt.json \
		--hash-file $(ISO_REC_DIR)/california_statutory_conformity_receipt.json \
		--hash-file $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf \
		--hash-file $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
		--hash-file $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
		--hash-file $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
		--hash-file tools/california_statutory_verifier.cpp \
		--hash-file GEMINI.md \
		--hash-file NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md \
		$$EXTRA_HASH \
		--ssh-conf $(ISO_PACK_DIR)/ssh/99-pq-only.conf \
		--sbom $(ISO_REC_DIR)/cyclonedx_1_5_minimal_soup.json \
		--json $(ISO_REC_DIR)/iso_technical_evidence_receipt.json \
		--sha512sums $(ISO_REC_DIR)/SHA512SUMS.txt \
		--slhdsa-out $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa
	@TMPCHK=$$(mktemp -d); \
	cp -f $(ISO_REC_DIR)/* "$$TMPCHK/"; \
	cp -f $(ISO_ART_DIR)/iso_conformance_dossier_4page.pdf "$$TMPCHK/"; \
	for svg in $(ISO_ART_DIR)/*.svg; do [ -f "$$svg" ] && cp -f "$$svg" "$$TMPCHK/"; done; \
	cp -f $(ISO_PACK_DIR)/SOA_ISO27001_42001_IEC62304.md \
	      $(ISO_PACK_DIR)/CALIFORNIA_STATUTORY_CONFORMITY.md \
	      $(ISO_PACK_DIR)/README_ISO_KOLMOGOROV_DUMITRESCU_CALLOUT.md \
	      tools/california_statutory_verifier.cpp \
	      GEMINI.md \
	      NEON_OVERNIGHT_MASTER_WORK_ORDER_ISO_KOLMOGOROV_DUMITRESCU.md "$$TMPCHK/"; \
	for tok in $(DAEMON_ELFS); do [ "$$tok" = "--elf" ] && continue; [ -f "$$tok" ] && cp -f "$$tok" "$$TMPCHK/"; done; \
	(cd "$$TMPCHK" && sha512sum -c SHA512SUMS.txt); \
	rm -rf "$$TMPCHK"
	./bin/iso_evidence_verifier --verify-slhdsa $(ISO_REC_DIR)/SHA512SUMS.txt $(ISO_REC_DIR)/SHA512SUMS.txt.slhdsa

iso-clean:
	rm -f bin/iso_evidence_verifier bin/kolmogorov_dumitrescu_metrology_verifier bin/iso_conformance_pdf bin/iso_svg_plates bin/california_statutory_verifier
