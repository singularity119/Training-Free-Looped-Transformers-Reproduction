# Paired runtime compatibility review

User authorized native Torch and vendor fused preflight, each single A100, same inputs and tolerances. Prior forced-native bundle_v4 unsubmitted and superseded.

Observed actual image in attempt03: Python3.12.13, Torch2.10.0+cu128, CUDA12.8, Transformers5.3.0, A100-SXM4-80GB, five vendor symbols imported successfully. Local /tmp installation succeeded. No evidence of fused execution failure: prior guard rejected presence before model loading.

Pinned TF5.3 source dispatch reviewed: prefill causal_conv1d_fn + chunk_gated_delta_rule; cached decode causal_conv1d_update + fused_recurrent_gated_delta_rule; fused RMSNormGated. Cache adapter clones all four cache tensor fields before passes and restores fresh clones, supporting in-place kernels. Layer-boundary hooks do not require internal torch ops. Current CPU affected tests 21 passed, including exact-interface mismatch rejection and unchanged vendor symbols. Earlier native construction test passed against actual TF5.3 GatedDeltaNet. Both launch routes preserve identical checkpoint, representatives, BF16/eager full attention, 128-token limits and atol/rtol0.02.

Cannot verify remote vendor package signatures or execute CUDA kernels on the Mac. Bundle now checks all exact vendor call signatures, package versions and function origins before loading weights; fails explicitly if incompatible. Import success does not prove numerical/GPU compatibility. Runtime actual dispatch and first real fused calls recorded, then existing native-generate/step-logits/cache transaction checks exercise real kernels. No Torch/CUDA/vendor upgrade or uninstall. Native selects existing fallback symbols only within its process. Each attempt pip180s and submission+1500s unchanged.
