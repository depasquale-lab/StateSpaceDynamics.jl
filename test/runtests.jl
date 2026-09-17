using Aqua
using CSV
using DataFrames
using Distributions
using ForwardDiff
using JET
using JuliaFormatter
using LinearAlgebra
using Logging
using MAT
using Optim
using PDMats
using Pkg
using Printf
using Random
using StableRNGs
using StateSpaceDynamics
const SSD = StateSpaceDynamics
# The `Somata` submodule is opt-in — `using StateSpaceDynamics` does not export its
# symbols. This is exactly the line a user writes to reach the oscillator / AR models.
using StateSpaceDynamics.Somata
using SparseArrays
using StatsFuns
using SpecialFunctions
using Test

# Run docs/examples headless (no display window).
ENV["GKSwstype"] = "100"

# Keep the `Somata` attribution notice out of the test log — it would otherwise be
# emitted once, at whichever test builds the first structured model. The notice itself
# is covered by `test_somata_license_notice`, which clears and restores this variable.
ENV["SSD_SOMATA_QUIET"] = "1"

# In-repo sub-package of assertion helpers shared by `docs/examples/`
# tutorials. Pattern lifted from HiddenMarkovModels.jl's `HMMTest`.
Pkg.develop(; path=joinpath(dirname(@__DIR__), "libs", "SSDTest"))
using SSDTest

@testset verbose = true "StateSpaceDynamics.jl" begin
    # Package-wide quality tests
    @testset verbose = true "Package Quality" begin
        @testset "Aqua.jl" begin
            Aqua.test_all(StateSpaceDynamics; ambiguities=false)
            @test isempty(Test.detect_ambiguities(StateSpaceDynamics))
        end

        @testset "Code Formatting" begin
            @test JuliaFormatter.format(StateSpaceDynamics; verbose=false, overwrite=false)
        end

        @testset "JET.jl Code Linting" begin
            # Skip pre-release versions of Julia, which JET does not yet support.
            if (v"1.11" <= VERSION) && isempty(VERSION.prerelease)
                JET.test_package(StateSpaceDynamics; target_modules=(StateSpaceDynamics,))
            end
        end
    end

    # Linear Dynamical Systems Tests
    @testset verbose = true "Linear Dynamical Systems" begin
        include("LinearDynamicalSystems/SLDS.jl")
        @testset "SLDS" begin
            @testset "Validation" begin
                test_valid_SLDS_happy_path()
                test_valid_SLDS_dimension_mismatches()
                test_valid_SLDS_nonstochastic_rows_and_invalid_Z0()
                test_valid_SLDS_mixed_observation_model_types()
                test_valid_SLDS_inconsistent_latent_or_obs_dims()
                test_SLDS_sampling_gaussian()
                test_SLDS_sampling_poisson()
                test_SLDS_deterministic_transitions()
                test_SLDS_single_trial()
                test_SLDS_reproducibility()
                test_SLDS_single_state_edge_case()
                test_SLDS_minimal_dimensions()
                test_SLDS_rand_integer_overload()
                test_valid_SLDS_probability_helper_functions()
            end

            @testset "Gradient and Hessian" begin
                test_SLDS_gradient_numerical()
                test_SLDS_hessian_numerical()
                test_SLDS_gradient_single_timestep_gaussian()
                test_SLDS_gradient_single_timestep_poisson()
                test_SLDS_hessian_single_timestep_gaussian()
                test_SLDS_hessian_single_timestep_poisson()
                test_SLDS_gradient_reduces_to_single_LDS()
                test_SLDS_hessian_block_structure_gaussian()
                test_SLDS_gradient_weight_normalization()
            end

            @testset "Smoothing" begin
                test_SLDS_smooth_basic()
                test_SLDS_smooth_reduces_to_single_LDS()
                test_SLDS_smooth_with_realistic_weights()
                test_SLDS_smooth_consistency_with_gradients()
                test_SLDS_smooth_entropy_calculation()
                test_SLDS_smooth_covariance_symmetry()
                test_SLDS_smooth_different_weight_patterns()
            end

            @testset "Weighted M-step" begin
                test_weighted_update_initial_state_mean()
                test_weighted_update_A_b()
                test_weighted_update_Q()
                test_weighted_gradient_linearity()
                test_zero_weights_behavior()
            end

            @testset "EM Algorithm" begin
                test_SLDS_sample_posterior_basic()
                test_SLDS_estep_basic()
                test_SLDS_mstep_updates_parameters()
                test_SLDS_fit_runs_to_completion()
                test_SLDS_fit_elbo_generally_increases()
                test_SLDS_fit_multitrial()
                test_SLDS_fit_shapes_and_validation()
                test_SLDS_shared_initial_state()
                test_SLDS_estep_elbo_components()
                test_SLDS_elbo_matches_LDS_marginal_K1()
                test_SLDS_public_elbo()
                test_SLDS_smooth_infer_basic()
                test_SLDS_smooth_infer_shapes()
                test_SLDS_smooth_infer_deterministic_and_modes()
                test_SLDS_smooth_infer_K1()
                test_SLDS_smooth_infer_recovers_distinct_regimes()
                test_SLDS_smooth_infer_cov_and_elbo()
                test_SLDS_num_samples()
                test_SLDS_smooth_elbo_monotone()
                test_SLDS_cov_correction_matches_elbo_hessian()
                test_SLDS_smooth_given_w_validation()
                test_SLDS_loglikelihood_returns_elbo()
                test_SLDS_fit_smoothing_iters()
                test_SLDS_no_priors_zero_prior_logdensity()
                test_SLDS_x0_niw_prior()
                test_SLDS_joint_sample_reproduces_cross_covariance()
            end

            @testset "Poisson SLDS" begin
                test_SLDS_sampling_poisson_extended()
                test_SLDS_gradient_numerical_poisson()
                test_SLDS_hessian_block_structure_poisson()
                test_SLDS_smooth_basic_poisson()
                test_SLDS_estep_basic_poisson()
                test_SLDS_mstep_updates_parameters_poisson()
                test_SLDS_fit_runs_to_completion_poisson()
                test_SLDS_fit_elbo_generally_increases_poisson()
                test_SLDS_fit_multitrial_poisson()
                test_SLDS_poisson_count_validation()
                test_SLDS_poisson_d_interpretation()
                test_SLDS_gradient_weight_normalization_poisson()
                test_SLDS_smooth_infer_poisson()
            end

            @testset "Control inputs (ux/uy)" begin
                test_SLDS_input_dim_validation()
                test_SLDS_sampling_with_inputs()
                test_SLDS_missing_input_throws()
                test_SLDS_gradient_numerical_with_inputs()
                test_SLDS_hessian_numerical_with_inputs_poisson()
                test_SLDS_fit_with_inputs_gaussian()
                test_SLDS_fit_with_inputs_poisson()
            end
        end

        include("LinearDynamicalSystems/GaussianLDS.jl")
        @testset "Gaussian LDS" begin
            @testset "Constructors" begin
                test_lds_with_params()
                test_gaussian_obs_constructor_type_preservation()
                test_gaussian_lds_constructor_type_preservation()
                test_gaussian_sample_type_preservation()
                test_gaussian_fit_type_preservation()
                test_gaussian_loglikelihood_type_preservation()
            end

            @testset "Smoothing" begin
                test_Gradient()
                test_Hessian()
                test_smooth()
            end

            @testset "Log-likelihood" begin
                test_joint_loglikelihood_matches_mvnormal()
                test_gaussian_gradient_nondiag()
                test_gaussian_hessian_nondiag()
            end

            @testset "EM Algorithm" begin
                test_estep()
                test_initial_observation_parameter_updates()
                test_state_model_parameter_updates()
                test_obs_model_parameter_updates()
                test_initial_observation_parameter_updates(3)
                test_state_model_parameter_updates(3)
                test_obs_model_parameter_updates(3)
                test_EM()
                test_EM(3)
                test_gaussian_public_elbo()
                test_gaussian_iw_priors_shape_map_and_R_sanity()
                test_x0_niw_prior_map_and_degradation()
                test_gaussian_update_R_matches_residual_cov()
                test_gaussian_weighting_equiv_to_duplication()
                test_td_mn_priors_shrink()
                test_td_with_uy()
                test_td_ragged_multi_trial()
                test_td_weighted_aggregator_matches_unweighted_with_inputs()
                test_mn_prior_type_decoupled_from_model_matrix()
            end
        end

        include("LinearDynamicalSystems/KalmanLDS.jl")
        @testset "LDS smoother + marginal LL" begin
            test_td_covariance_shared_across_trials()
            test_td_shared_cov_matches_per_trial_path()
            test_lds_with_B_input_equivalent_to_bias()
            test_td_fit_with_latent_input()
            test_td_sampling_zero_input_matches_no_input()
            test_td_fit_missing_u_errors()
            test_marginal_loglikelihood()
            test_marginal_ll_matches_naive_filter()
            test_marginal_ll_with_inputs()
            test_marginal_ll_ragged_trials()
            test_marginal_loglikelihood_aliases()
        end

        include("LinearDynamicalSystems/PoissonLDS.jl")
        @testset "Poisson LDS" begin
            @testset "Constructors" begin
                test_PoissonLDS_with_params()
                test_pobs_constructor_type_preservation()
                test_plds_constructor_type_preservation()
                test_poisson_sample_type_preservation()
                test_poisson_fit_type_preservation()
                test_poisson_loglikelihood_type_preservation()
            end

            @testset "Smoothing" begin
                test_Gradient()
                test_Hessian()
                test_smooth()
            end

            @testset "Log-likelihood" begin
                test_joint_loglikelihood_matches_distributions()
                test_joint_loglikelihood_multitrial()
                test_newton_objective_is_joint_loglikelihood()
                test_poisson_gradient_nondiag()
                test_poisson_hessian_nondiag()
            end

            @testset "Priors - Poisson LDS" begin
                test_poisson_map_step_improves_Q()
                test_poisson_gradient_shape_and_finiteness()
                test_poisson_cd_prior_shrink()
                test_poisson_ab_prior_shrink()
                test_poisson_unstable_init_no_blowup()
            end

            @testset "EM Algorithm" begin
                test_parameter_gradient()
                test_initial_observation_parameter_updates()
                test_state_model_parameter_updates()
                test_initial_observation_parameter_updates(3)
                test_state_model_parameter_updates(3)
                test_EM()
                test_EM(3)
                test_EM_matlab()
                test_poisson_public_elbo()
                test_poisson_latent_inputs()
                test_poisson_obs_inputs()
                test_poisson_map_step_improves_Q()
                test_poisson_gradient_shape_and_finiteness()
            end
        end
    end

    # Structured state models ported from somata (oscillators, AR(p))
    @testset verbose = true "Somata" begin
        @testset verbose = true "Oscillator" begin
            include("Somata/Oscillator.jl")

            @testset "Construction" begin
                test_osc_construction_from_omega()
                test_osc_construction_from_hz()
                test_osc_construction_validation()
                test_osc_rotation_helpers()
                test_osc_lds_wrapper()
                test_osc_to_gaussian_state_model()
            end

            @testset "M-step" begin
                test_osc_mstep_matches_numerical_optimum()
                test_osc_mstep_preserves_structure()
                test_osc_fit_bool_gating()
            end

            @testset "EM Algorithm" begin
                test_osc_em_recovers_parameters()
                test_osc_em_multi_component_multi_trial()
                test_osc_em_recovers_P0()
                test_osc_constrained_elbo_below_unconstrained()
            end

            @testset "Priors" begin
                test_osc_vm_prior_pulls_frequency()
                test_osc_ig_prior_shrinks_variance()
                test_osc_per_component_priors()
                test_osc_prior_expansion()
                test_osc_prior_helpers()
            end

            @testset "Theoretical Spectra" begin
                test_osc_theoretical_spectrum()
                test_osc_theoretical_phase()
                test_osc_spectral_coeff_degenerate_cases()
            end

            @testset "Pretty Printing" begin
                test_osc_show()
            end
        end

        @testset verbose = true "AutoRegressive" begin
            include("Somata/AutoRegressive.jl")

            @testset "Construction" begin
                test_ar_construction_single()
                test_ar_construction_scalar_coeff()
                test_ar_construction_multi_component()
                test_ar_construction_validation()
                test_ar_lds_wrapper()
                test_ar_to_gaussian_state_model()
            end

            @testset "M-step" begin
                test_ar_mstep_matches_numerical_optimum()
                test_ar_mstep_preserves_structure()
                test_ar_fit_bool_gating()
            end

            @testset "EM Algorithm" begin
                test_ar_em_recovers_parameters()
                test_ar_em_ar1()
                test_ar_em_mixed_orders()
                test_ar_q_floor_does_not_perturb_fit()
                test_ar_constrained_elbo_below_unconstrained()
            end

            @testset "Priors" begin
                test_ar_ig_prior_shrinks_variance()
                test_ar_per_component_priors()
            end

            @testset "Pretty Printing" begin
                test_ar_show()
            end
        end

        @testset verbose = true "Composite" begin
            include("Somata/Composite.jl")

            @testset "Construction" begin
                test_composite_construction()
                test_composite_plus_flattens()
                test_composite_construction_validation()
                test_composite_lds_wrapper()
                test_composite_to_gaussian_state_model()
            end

            @testset "M-step" begin
                test_composite_mstep_matches_numerical_optimum()
                test_composite_mstep_preserves_structure()
                test_composite_fit_bool_gating()
            end

            @testset "EM Algorithm" begin
                test_composite_single_component_matches_standalone()
                test_composite_em_recovers_parameters()
                test_composite_order_invariance()
                test_composite_elbo_below_unconstrained()
            end

            @testset "Priors" begin
                test_composite_priors_contribute()
            end

            @testset "Generic machinery" begin
                test_composite_generic_paths()
                test_composite_type_preservation()
                test_composite_inputs_refused()
            end

            @testset "Pretty Printing" begin
                test_composite_show()
            end
        end

        @testset verbose = true "Integration" begin
            include("Somata/Integration.jl")

            @testset "Switching (SLDS)" begin
                test_slds_osc_construction()
                test_slds_osc_sampling()
                test_slds_osc_fit()
                test_slds_osc_fit_with_priors()
                test_slds_ar_fit()
                test_slds_regimes_must_share_state_model_type()
            end

            @testset "Poisson observations" begin
                test_poisson_obs_with_oscillator_latent()
                test_poisson_obs_with_ar_latent()
                test_poisson_obs_state_prior_contributes()
            end

            @testset "Marginal log-likelihood" begin
                test_structured_loglikelihood_matches_gaussian_equivalent()
                test_structured_converged_elbo_equals_marginal_loglikelihood()
                test_structured_loglikelihood_increases_over_em()
                test_structured_loglikelihood_shapes_and_aliases()
            end

            @testset "Structured blocks / steady state" begin
                test_structured_state_block_sizes()
                test_structured_steady_state_fit()
            end

            @testset "Smoother and workspaces" begin
                test_structured_smooth()
                test_structured_ragged_multitrial()
                test_kalman_workspace_constructible_for_structured()
                test_state_prior_accessors()
            end

            @testset "Type preservation" begin
                test_structured_type_preservation()
            end

            @testset "Unsupported inputs" begin
                test_structured_inputs_refused()
            end

            @testset "License notice" begin
                test_somata_license_notice()
            end
        end

        @testset verbose = true "Oscillator Search (dOsc)" begin
            include("Somata/OscillatorSearch.jl")

            @testset "Building blocks" begin
                test_dosc_fit_ar()
                test_dosc_estimate_r()
                test_dosc_initialize_allosc()
                test_dosc_find_knee()
                test_dosc_ebic()
                test_dosc_innovations()
            end

            @testset "Search" begin
                test_dosc_search()
                test_dosc_model_select()
                test_dosc_options()
                test_dosc_spec_show()
            end

            @testset "Frequency range and sampling rate" begin
                test_dosc_no_sampling_rate()
                test_dosc_low_sampling_rate()
                test_dosc_near_dc_candidates()
            end

            @testset "Residual diagnostics" begin
                test_residual_diagnostics()
                test_diagnose_residuals()
            end
        end
    end

    # Optimization primitives (line search + Newton)
    @testset verbose = true "Optimization" begin
        include("Optimization/Optimization.jl")
        test_backtracking_min_sense_decreases()
        test_backtracking_max_sense_increases()
        test_cubic_step_root_selection()
        test_backtracking_returns_best_on_exhaustion()
        test_newton_smooth_no_linesearch_converges()
        test_newton_smooth_returns_false_on_linesearch_stall()
        test_newton_smooth_returns_false_on_max_iter()
    end

    # Utilities Tests
    @testset verbose = true "Utilities" begin
        include("Utilities/Utilities.jl")
        test_block_tridgm()
        test_gaussian_entropy()
        test_valid_Σ()

        @testset "Block Tridiagonal Inverse" begin
            test_block_tridiagonal_inverse_mutating()
            test_block_tridiagonal_inverse_logdet()
            test_block_tridiagonal_solve()
            test_block_tridiagonal_solve_spd()
        end

        @testset "Structured blocks" begin
            test_block_diagonal_matrix()
            test_uniform_blocks()
        end

        @testset "Steady-state block tridiagonal" begin
            test_block_tridiagonal_steady_state()
        end

        @testset "Covariance info-form update" begin
            test_info_update()
        end
    end

    # Conjugate-prior helpers (IW / MN MAP + log-prior terms)
    @testset verbose = true "Priors" begin
        include("Priors/Priors.jl")
        test_iw_prior_helpers()
        test_mn_prior_helpers()
    end

    @testset verbose = true "Null Models" begin
        include("NullModels/NullModels.jl")
        test_null_intercept_matches_mvnormal_loglik()
        test_null_heldout_ll_matches_plugin_gaussian()
        test_null_inputs_collapses_to_intercept_when_no_inputs()
        test_null_inputs_recovers_signal()
        test_null_var_recovers_true_F()
        test_null_capacity_ordering()
        test_null_input_shift_alignment()
        test_null_ragged_trials()
        test_null_single_trial_var_falls_back_to_R()
        test_null_R_prior_shifts_logmap_by_iw_term()
        test_null_mn_prior_shifts_logmap_by_mn_term()
        test_null_all_priors_active_returns_finite_lls()
        test_null_construction_validates_arguments()
        test_null_baseline_name_rejects_contradicting_keywords()
        test_null_structural_fields_are_immutable()
        test_null_observation_shape_mismatch_throws()
        test_null_input_shape_mismatch_throws()
        test_null_var_requires_tsteps_ge_2()
        test_null_rank_deficient_design_throws()
        test_nobs_counts_scalar_observations()
        test_nullloglikelihood_matches_intercept_baseline()
        test_r2_cox_snell_formula()
        test_r2_variants()
        test_r2_baseline_selection()
        test_r2_null_inputs_ux_vs_uy()
        test_r2_input_baselines_collapse_without_inputs()
        test_null_zero_input_dim_baselines()
        test_r2_forwards_R_prior()
        test_r2_ground_truth_beats_null_heldout()
        test_r2_rejects_plds_and_slds()
    end

    # Validation Tests
    @testset verbose = true "Validation" begin
        include("Validation/Valid.jl")

        @testset "Probability Vector Validation" begin
            test_validate_probvec()
        end

        @testset "LDS Validation" begin
            test_validate_LDS_gaussian()
            test_validate_LDS_poisson()
            test_validate_LDS_dimension_mismatch()
            test_validate_LDS_non_positive_definite()
            test_validate_LDS_wrong_fit_bool_length()
            test_validate_LDS_poisson_extreme_d()
            test_validate_LDS_asymmetric_covariance()
            test_validate_LDS_poisson_fit_bool_length()
        end

        @testset "Model Validators (per-field)" begin
            test_validate_state_model_fields()
            test_validate_obs_model_gaussian_fields()
            test_validate_obs_model_poisson_fields()
        end

        @testset "Validation Error Messages" begin
            test_validation_error_messages()
        end
    end

    # Preprocessing Tests
    @testset verbose = true "Preprocessing" begin
        include("Preprocessing/Preprocessing.jl")
        @testset verbose = true "PPCA" begin
            test_PPCA_with_params()
            test_PPCA_E_and_M_Step()
            test_PPCA_mstep_sigma_uses_new_W()
            test_PPCA_fit()
            test_PPCA_samples()
        end
    end

    # Pretty Printing Tests
    @testset verbose = true "Pretty Printing" begin
        include("PrettyPrinting/PrettyPrinting.jl")
        test_pretty_printing()
    end

    # Docs/examples tests. Pattern lifted from HiddenMarkovModels.jl.
    @testset verbose = true "Docs Examples" begin
        examples_src = joinpath(dirname(@__DIR__), "docs", "examples")
        for file in sort(readdir(examples_src))
            endswith(file, ".jl") || continue
            @testset "Example - $file" begin
                include(joinpath(examples_src, file))
            end
        end
    end
end
