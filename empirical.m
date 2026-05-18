% Applies the thresholded-region entropy balance to two-photon calcium
% imaging data from Kumar et al. (2021), PLoS Comput Biol.
% Same dataset as the info_flow paper (five mice, six retinotopically
% defined visual areas, resting-state recordings).
%
% DATA AVAILABILITY:
%   The two-photon dataset is publicly available at:
%   https://figshare.com/articles/dataset/13476522
%
%   Download the five .mat files (M1.mat ... M5.mat) and place them in
%   a folder. Set the data_dir variable below to point to that folder.
%   Default assumes ~/Dropbox/Two_Photon/ on macOS/Linux.
%
% DATA STRUCTURE:
%   M{n}.mat  ->  movie [H x W x T],  map [H x W]
%   map values: 1=AL, 2=AM, 3=LM, 4=PM, 5=RL, 6=V1
%   movie: wide-field fluorescence frames (pixels x time)
%   T ~ 540 frames (M4, M5) or ~ 2184 frames (M1-M3) at 20 Hz
%
% POPULATION STATE-SPACE FRAMING:
%   Each time point t is represented by the pixel/ROI-level fluorescence
%   feature vector x(t) = [r_1(t), ..., r_N(t)].
%   PCA across the full pooled population gives the state trajectory
%   z(t) = [PC_1(t), PC_2(t)] in the empirical neural state space.
%   All density, entropy, volume, and entropy-balance quantities are
%   computed in this PC state space, NOT in cortical image space.
%
% EMPIRICAL DECOMPOSITION (Reynolds moving-boundary identity applied to data):
%
%   s_total(t)    = (1/V) dS/dt
%   s_interior(t) = (1/V) int_{R(t)} d_t sigma_hat dz
%   s_thresh(t)   = sigma_dR * d(log V)/dt,   sigma_dR = -c*log(c)
%   s_pred(t)     = s_interior(t) + s_thresh(t)
%
% KEY EMPIRICAL QUANTITIES (the main outputs of this script):
%   RMS(s_thresh) / RMS(s_interior) — relative RMS magnitude of the
%     threshold-boundary term compared with the interior term
%   RMS(s_thresh) / RMS(s_total)   — relative RMS magnitude of the
%     threshold-boundary term compared with the measured total
%
% Note: these are RMS magnitude ratios, not additive fractions of signed
% time series, and not causal attribution percentages.
%
% RECONSTRUCTION ERROR:
%   RMSE between s_total and s_pred is a numerical consistency check —
%   since both sides are computed from the same estimated density field,
%   low error confirms consistent finite-difference accounting, not a
%   new scientific discovery.
%
% INTERPRETATION:
%   This script applies the identity to real data. It does NOT validate
%   the identity (the synthetic simulation does that). It asks whether
%   the moving-boundary term is non-negligible in real neural state space.
%   It does NOT estimate biological entropy production Pi or entropy
%   current J.
%
% SENSITIVITY CHECKS RUN:
%   - Multiple window lengths (win_sec_list)
%   - Detrending on and off (detrend_list)
%   - Optional shuffled control (random time permutation of PC trajectory; off by default)
%   - All five mice; group-level summary across mice
%
% DEPENDENCIES: MATLAB Statistics and Machine Learning Toolbox (for pca()).
%   All other functions use base MATLAB only.
%
% AUTHORS: Fagerholm & Brazdil (2025)
% REFERENCE: "Entropy dynamics in thresholded neural state space"

clear; clc; close all;

% =========================================================================
% 1. PARAMETERS
% =========================================================================

% Path to folder containing M1.mat ... M5.mat
% Edit this to match your local data location.
data_dir    = fullfile(getenv('HOME'), '/Library/CloudStorage/Dropbox', 'Two_Photon');
mouse_ids   = 1:5;              % Run all five mice
K_pca       = 2;                % PCs (2 for grid-based density estimation)
fs          = 20;               % Sampling rate (Hz)

% Sensitivity: window half-widths in seconds (full window = 2*w+1 frames)
win_sec_list    = [5, 10, 15];  % corresponds to ~10, 20, 30 s full windows
step_sec        = 1;            % step between window centres (s)
smooth_sigma_bins = 2.0;        % Gaussian smoothing SD in grid cells

% Sensitivity: detrending
detrend_list    = [true, false]; % run with and without linear detrending

% Shuffle control (random time permutation of PC trajectory)
% Set n_shuffle = 0 to skip entirely (recommended for initial runs).
% Set n_shuffle = 100 to build a proper null distribution, but this
% requires also changing ratio_int_shuf/ratio_tot_shuf to [n_mice x n_shuffle x n_c]
% and looping si = 1:n_shuffle with a fresh randperm(T) each time.
% With n_shuffle = 1 the result is a single illustrative sanity check,
% not a null distribution, and should not be reported as such.
n_shuffle       = 0;            % 0 = skip; 1 = single illustrative sanity check; >1 requires extending storage/loop

% Density grid
% Use 1st/99th percentiles with 25% padding to reduce boundary escape.
% Empirical PC trajectories have heavier tails than synthetic data.
n_grid      = 60;
grid_pad    = 0.25;          % fractional padding beyond [grid_pct_lo, grid_pct_hi]
grid_pct_lo = 1;             % lower percentile for grid range
grid_pct_hi = 99;            % upper percentile for grid range

% Thresholds
c_fractions = [0.05, 0.10, 0.20, 0.35];

% Quality control
eps_reg            = 1e-12;
V_min_frac         = 0.001;
boundary_warn_frac = 0.03;    % warn if >3% outside grid (wider grid warrants slightly higher tolerance)

% Figure: which mouse/window/detrend to show
fig_mouse_id   = 3;
fig_win_sec    = 15;
fig_detrend    = true;
fig_ic_pub     = 2;   % threshold index (10% of mean peak)

% =========================================================================
% 2. PREALLOCATE GROUP RESULTS
% =========================================================================
% Store thresh/interior and thresh/total ratios for each combination of
% mouse, window size, detrend setting, and threshold.

n_mice   = length(mouse_ids);
n_wins_s = length(win_sec_list);
n_det    = length(detrend_list);
n_c      = length(c_fractions);

% [mouse x win_size x detrend x threshold]
ratio_int_all  = nan(n_mice, n_wins_s, n_det, n_c);  % thresh/interior
ratio_tot_all  = nan(n_mice, n_wins_s, n_det, n_c);  % thresh/total
rmse_all       = nan(n_mice, n_wins_s, n_det, n_c);
rel_err_all    = nan(n_mice, n_wins_s, n_det, n_c);

% Shuffle control ratios [mouse x threshold]
% NOTE: only valid for n_shuffle = 1 (single sanity check).
% For a proper null distribution, extend to [n_mice x n_shuffle x n_c]
% and loop over shuffles with a fresh randperm(T) each time.
ratio_int_shuf = nan(n_mice, n_c);
ratio_tot_shuf = nan(n_mice, n_c);

% Storage for the figure-mouse run
fig_rho_saved  = [];
fig_LHS_norm   = [];
fig_s_interior = [];
fig_s_thresh   = [];
fig_t_int      = [];
fig_c_values   = [];
fig_pc1_c      = [];
fig_pc2_c      = [];
fig_t_win_sec  = [];

% =========================================================================
% 3. MAIN LOOP: mice x window sizes x detrend settings
% =========================================================================

for mi = 1:n_mice
    mouse_id = mouse_ids(mi);
    fprintf('\n========================================\n');
    fprintf('Mouse M%d\n', mouse_id);
    fprintf('========================================\n');

    % --- Load data ---
    load(fullfile(data_dir, sprintf('M%d.mat', mouse_id)));  % movie, map
    [H, W, T] = size(movie);
    fprintf('  Movie: [%d x %d x %d],  %.1f s\n', H, W, T, T/fs);

    % --- Flatten and mask ---
    Y_raw    = reshape(movie, H*W, T)';   % [T x N]
    map_flat = reshape(map, H*W, 1);
    valid_feat = map_flat > 0;
    Y_raw = Y_raw(:, valid_feat);

    col_var  = var(Y_raw, 0, 1);
    good_col = isfinite(col_var) & col_var > 0 & all(isfinite(Y_raw), 1);
    Y_raw = Y_raw(:, good_col);
    fprintf('  Retained pixel/ROI features: %d\n', size(Y_raw, 2));

    for di = 1:n_det
        do_detrend = detrend_list(di);
        det_str = 'detrend_off';
        if do_detrend, det_str = 'detrend_on'; end

        % --- Preprocess ---
        Y = Y_raw;
        if do_detrend
            Y = detrend(Y, 'linear');
        end
        Y = (Y - mean(Y,1)) ./ (std(Y,0,1) + eps_reg);   % z-score

        % --- PCA (use full output to get correct variance explained) ---
        % pca() with 'NumComponents' only returns K eigenvalues, making
        % sum(latent) equal to retained-only variance. We use the 'explained'
        % output which reports each component's share of TOTAL variance.
        % Suppress the T-squared linear-dependence warning that fires when
        % N_features >> T (always true for imaging data; warning is harmless).
        warning('off', 'stats:pca:ColRankDefX');
        [~, score_full, ~, ~, explained] = pca(Y, 'NumComponents', K_pca, 'Rows', 'complete');
        warning('on',  'stats:pca:ColRankDefX');
        X = score_full(:, 1:K_pca);   % [T x K]

        fprintf('  [%s] PC1: %.1f%%,  PC2: %.1f%%,  total: %.1f%% of full variance\n', ...
                det_str, explained(1), explained(2), sum(explained(1:2)));

        % --- Density grid (fixed from full trajectory) ---
        pc1_lo = prctile(X(:,1),grid_pct_lo);  pc1_hi = prctile(X(:,1),grid_pct_hi);
        pc2_lo = prctile(X(:,2),grid_pct_lo);  pc2_hi = prctile(X(:,2),grid_pct_hi);
        pad1 = (pc1_hi-pc1_lo)*grid_pad;
        pad2 = (pc2_hi-pc2_lo)*grid_pad;
        pc1_edges = linspace(pc1_lo-pad1, pc1_hi+pad1, n_grid+1);
        pc2_edges = linspace(pc2_lo-pad2, pc2_hi+pad2, n_grid+1);
        dpc1 = pc1_edges(2)-pc1_edges(1);
        dpc2 = pc2_edges(2)-pc2_edges(1);
        dv   = dpc1*dpc2;
        pc1_c = 0.5*(pc1_edges(1:end-1)+pc1_edges(2:end));
        pc2_c = 0.5*(pc2_edges(1:end-1)+pc2_edges(2:end));
        total_grid_area = (pc1_edges(end)-pc1_edges(1))*(pc2_edges(end)-pc2_edges(1));
        V_min = V_min_frac * total_grid_area;

        for wi_s = 1:n_wins_s
            win_sec  = win_sec_list(wi_s);
            win_half = round(win_sec * fs);
            step_fr  = round(step_sec * fs);

            t_centres = (win_half+1) : step_fr : (T-win_half);
            n_wins    = length(t_centres);

            % Skip this window size if the recording is too short to fit
            % at least 3 windows (need 2 interior points for central differences)
            if n_wins < 3
                fprintf('  [%s, win=%.0fs] SKIPPED — recording too short (%d windows)\n', ...
                        det_str, 2*win_sec, n_wins);
                continue;
            end

            fprintf('  [%s, win=%.0fs] %d windows\n', det_str, 2*win_sec, n_wins);

            % Warn if fewer than 10 windows: ratios will be unreliable.
            % M4/M5 at 20s window fall into this category.
            if n_wins < 10
                fprintf('    WARNING: only %d windows — ratios unreliable\n', n_wins);
            end

            t_win_sec_v = (t_centres-1) / fs;
            dt_win    = t_win_sec_v(2) - t_win_sec_v(1);

            % --- Sliding-window density estimation ---
            rho_s   = zeros(n_grid, n_grid, n_wins);
            sigma_s = zeros(n_grid, n_grid, n_wins);
            frac_out = zeros(1, n_wins);

            for w = 1:n_wins
                tc   = t_centres(w);
                idx  = (tc-win_half):(tc+win_half);
                Xwin = X(idx,:);
                [rho_w, fo] = estimate_density_2d(Xwin(:,1), Xwin(:,2), ...
                                  pc1_edges, pc2_edges, dv, smooth_sigma_bins);
                rho_s(:,:,w)   = rho_w;
                sigma_s(:,:,w) = -rho_w .* log(rho_w + eps_reg);
                frac_out(w)    = fo;
            end

            if max(frac_out) > boundary_warn_frac
                fprintf('    WARNING: up to %.1f%% outside grid\n', 100*max(frac_out));
            end

            % --- Threshold values ---
            peak_rho  = arrayfun(@(w) max(max(rho_s(:,:,w))), 1:n_wins);
            mean_peak = mean(peak_rho);
            c_vals    = c_fractions * mean_peak;

            % --- Entropy balance ---
            n_int_w = n_wins - 2;
            t_int_v = t_win_sec_v(2:end-1);

            for ic = 1:n_c
                c        = c_vals(ic);
                sigma_dR = -c * log(c);

                S_t = zeros(1, n_wins);
                V_t = zeros(1, n_wins);
                for w = 1:n_wins
                    mask = rho_s(:,:,w) > c;
                    V_t(w) = sum(mask(:)) * dv;
                    tmp    = sigma_s(:,:,w) .* mask;
                    S_t(w) = sum(tmp(:)) * dv;
                end

                dS_dt    = central_diff(S_t, dt_win);
                dlogV_dt = central_diff(log(V_t + eps_reg), dt_win);

                int_dt_sig = zeros(1, n_int_w);
                for ki = 1:n_int_w
                    w  = ki+1;
                    ds = (sigma_s(:,:,w+1)-sigma_s(:,:,w-1)) / (2*dt_win);
                    mk = rho_s(:,:,w) > c;
                    int_dt_sig(ki) = sum(ds(mk)) * dv;
                end

                V_int = V_t(2:end-1);
                vm    = (V_int > V_min) & arrayfun(@(ki) sum(sum(rho_s(:,:,ki+1)>c))>0, 1:n_int_w);

                if sum(vm) < 3, continue; end

                s_tot_v = dS_dt(vm) ./ max(V_int(vm), eps_reg);
                s_int_v = int_dt_sig(vm) ./ max(V_int(vm), eps_reg);
                s_thr_v = sigma_dR * dlogV_dt(vm);
                s_pred_v = s_int_v + s_thr_v;

                rms_tot = sqrt(mean(s_tot_v.^2));
                rms_int = sqrt(mean(s_int_v.^2));
                rms_thr = sqrt(mean(s_thr_v.^2));
                rmse    = sqrt(mean((s_tot_v - s_pred_v).^2));
                rel_err = rmse / (rms_tot + eps_reg);

                ratio_int_all(mi, wi_s, di, ic) = rms_thr / (rms_int + eps_reg);
                ratio_tot_all(mi, wi_s, di, ic) = rms_thr / (rms_tot + eps_reg);
                rmse_all(mi, wi_s, di, ic)      = rmse;
                rel_err_all(mi, wi_s, di, ic)   = rel_err;
            end % threshold loop

            % --- Save full arrays for figure mouse ---
            if mouse_id == fig_mouse_id && win_sec == fig_win_sec && do_detrend == fig_detrend
                % Recompute full (not just valid-masked) arrays for figure
                fig_c_values   = c_vals;
                fig_t_int      = t_int_v;
                fig_t_win_sec  = t_win_sec_v;
                fig_rho_saved  = rho_s;
                fig_pc1_c      = pc1_c;
                fig_pc2_c      = pc2_c;
                fig_LHS_norm   = zeros(n_c, n_int_w);
                fig_s_interior = zeros(n_c, n_int_w);
                fig_s_thresh   = zeros(n_c, n_int_w);

                for ic = 1:n_c
                    c        = c_vals(ic);
                    sigma_dR = -c * log(c);
                    S_t = zeros(1, n_wins);  V_t = zeros(1, n_wins);
                    for w = 1:n_wins
                        mask = rho_s(:,:,w) > c;
                        V_t(w) = sum(mask(:))*dv;
                        tmp    = sigma_s(:,:,w) .* mask;
                        S_t(w) = sum(tmp(:))*dv;
                    end
                    dS_dt    = central_diff(S_t, dt_win);
                    dlogV_dt = central_diff(log(V_t+eps_reg), dt_win);
                    int_dt_sig = zeros(1, n_int_w);
                    for ki = 1:n_int_w
                        w  = ki+1;
                        ds = (sigma_s(:,:,w+1)-sigma_s(:,:,w-1))/(2*dt_win);
                        mk = rho_s(:,:,w) > c;
                        int_dt_sig(ki) = sum(ds(mk))*dv;
                    end
                    V_int = V_t(2:end-1);
                    fig_LHS_norm(ic,:)   = dS_dt ./ max(V_int, eps_reg);
                    fig_s_interior(ic,:) = int_dt_sig ./ max(V_int, eps_reg);
                    fig_s_thresh(ic,:)   = sigma_dR * dlogV_dt;
                end
            end

        end % window size loop

        % --- Shuffle control (once per mouse per detrend setting, default win) ---
        if n_shuffle > 0 && di == 1   % run only for detrend_on as primary
            win_sec_shuf  = fig_win_sec;
            win_half_shuf = round(win_sec_shuf * fs);
            step_fr_shuf  = round(step_sec * fs);
            t_cen_shuf    = (win_half_shuf+1):step_fr_shuf:(T-win_half_shuf);
            n_wins_shuf   = length(t_cen_shuf);
            dt_shuf       = (t_cen_shuf(2)-t_cen_shuf(1)) / fs;

            % Circular shift preserves local temporal structure and is not a
            % meaningful null. Instead, randomly permute the time order of the
            % PC trajectory. This preserves the empirical marginal distribution
            % in PC space but destroys temporal ordering, so sliding windows
            % sample random state points rather than contiguous dynamics.
            X_shuf   = X(randperm(T), :);

            rho_shuf   = zeros(n_grid, n_grid, n_wins_shuf);
            sigma_shuf = zeros(n_grid, n_grid, n_wins_shuf);
            for w = 1:n_wins_shuf
                tc   = t_cen_shuf(w);
                idx  = (tc-win_half_shuf):(tc+win_half_shuf);
                Xw   = X_shuf(idx,:);
                [rw,~] = estimate_density_2d(Xw(:,1), Xw(:,2), ...
                              pc1_edges, pc2_edges, dv, smooth_sigma_bins);
                rho_shuf(:,:,w)   = rw;
                sigma_shuf(:,:,w) = -rw.*log(rw+eps_reg);
            end

            pk_shuf  = arrayfun(@(w) max(max(rho_shuf(:,:,w))), 1:n_wins_shuf);
            c_shuf   = c_fractions * mean(pk_shuf);
            n_int_sh = n_wins_shuf - 2;

            for ic = 1:n_c
                c        = c_shuf(ic);
                sigma_dR = -c * log(c);
                S_sh = zeros(1,n_wins_shuf); V_sh = zeros(1,n_wins_shuf);
                for w = 1:n_wins_shuf
                    mask    = rho_shuf(:,:,w) > c;
                    V_sh(w) = sum(mask(:))*dv;
                    tmp     = sigma_shuf(:,:,w) .* mask;
                    S_sh(w) = sum(tmp(:))*dv;
                end
                dS_sh    = central_diff(S_sh, dt_shuf);
                dlogV_sh = central_diff(log(V_sh+eps_reg), dt_shuf);
                int_sh   = zeros(1, n_int_sh);
                for ki = 1:n_int_sh
                    w = ki+1;
                    ds = (sigma_shuf(:,:,w+1)-sigma_shuf(:,:,w-1))/(2*dt_shuf);
                    mk = rho_shuf(:,:,w) > c;
                    int_sh(ki) = sum(ds(mk))*dv;
                end
                V_int_sh = V_sh(2:end-1);
                vm_sh    = V_int_sh > V_min;
                if sum(vm_sh) < 3, continue; end
                s_tot_sh  = dS_sh(vm_sh) ./ max(V_int_sh(vm_sh), eps_reg);
                s_int_sh  = int_sh(vm_sh)  ./ max(V_int_sh(vm_sh), eps_reg);
                s_thr_sh  = sigma_dR * dlogV_sh(vm_sh);
                ratio_int_shuf(mi,ic) = sqrt(mean(s_thr_sh.^2)) / (sqrt(mean(s_int_sh.^2))+eps_reg);
                ratio_tot_shuf(mi,ic) = sqrt(mean(s_thr_sh.^2)) / (sqrt(mean(s_tot_sh.^2))+eps_reg);
            end
            fprintf('  Shuffle control computed (random time permutation).\n');
        end

    end % detrend loop
end % mouse loop

% =========================================================================
% 4. GROUP-LEVEL SUMMARY TABLE
% =========================================================================

fprintf('\n\n=== GROUP-LEVEL SUMMARY (thresh/interior and thresh/total RMS ratios) ===\n');
fprintf('Primary setting: detrend=ON\n\n');

di_primary = 1;   % index into detrend_list for detrend=true

for wi_s = 1:n_wins_s
    fprintf('--- Window: %.0f s full (half-width = %.0f s) ---\n', ...
            2*win_sec_list(wi_s), win_sec_list(wi_s));
    fprintf('%-10s', 'threshold');
    for mi = 1:n_mice
        fprintf('  M%d thr/int  M%d thr/tot', mouse_ids(mi), mouse_ids(mi));
    end
    fprintf('  mean_thr/int  mean_thr/tot\n');

    for ic = 1:n_c
        fprintf('%-10s', sprintf('%.0f%%', 100*c_fractions(ic)));
        ri_vals = ratio_int_all(:, wi_s, di_primary, ic);
        rt_vals = ratio_tot_all(:, wi_s, di_primary, ic);
        for mi = 1:n_mice
            fprintf('  %-12.3f  %-12.3f', ri_vals(mi), rt_vals(mi));
        end
        fprintf('  %-12.3f  %-12.3f\n', nanmean(ri_vals), nanmean(rt_vals));
    end
    fprintf('\n');
end

% Detrending sensitivity for default window
fprintf('--- Detrending sensitivity (full win=%.0fs, threshold=10%%) ---\n', 2*fig_win_sec);
ic_show = 2;
wi_show = find(win_sec_list == fig_win_sec, 1);
for di = 1:n_det
    det_str = 'detrend OFF'; if detrend_list(di), det_str = 'detrend ON'; end
    ri = ratio_int_all(:, wi_show, di, ic_show);
    rt = ratio_tot_all(:, wi_show, di, ic_show);
    fprintf('  %s:  mean thresh/interior = %.3f,  mean thresh/total = %.3f\n', ...
            det_str, nanmean(ri), nanmean(rt));
end

% Shuffle control summary
if n_shuffle > 0
    fprintf('\n--- Shuffle control (random time permutation, detrend=ON, full win=%.0fs) ---\n', 2*fig_win_sec);
    fprintf('%-10s  %-16s  %-16s\n', 'threshold', 'data thresh/int', 'shuffle thresh/int');
    wi_show = find(win_sec_list == fig_win_sec, 1);
    for ic = 1:n_c
        data_ri   = nanmean(ratio_int_all(:, wi_show, 1, ic));
        shuf_ri   = nanmean(ratio_int_shuf(:, ic));
        fprintf('%-10s  %-16.3f  %-16.3f\n', sprintf('%.0f%%', 100*c_fractions(ic)), ...
                data_ri, shuf_ri);
    end
    fprintf('Shuffle control: random time permutation of PC trajectory.\n');
    fprintf('This preserves the marginal distribution in PC space but destroys\n');
    fprintf('temporal ordering. Use as a sanity check only, not a formal null test.\n');
    fprintf('Time-shuffled ratios indicate how much threshold-boundary motion can\n');
    fprintf('arise from finite-window density estimation without the original\n');
    fprintf('temporal ordering. Larger empirical ratios suggest that structured\n');
    fprintf('temporal evolution contributes to the moving-boundary term.\n');
end

fprintf('\nNote on RMS ratios:\n');
fprintf('  thresh/interior = RMS(s_thresh) / RMS(s_interior)\n');
fprintf('    relative RMS magnitude of the boundary-motion term vs interior term\n');
fprintf('  thresh/total    = RMS(s_thresh) / RMS(s_total)\n');
fprintf('    relative RMS magnitude of the boundary-motion term vs measured total\n');
fprintf('  These are magnitude ratios, not additive fractions of signed signals.\n');
fprintf('\nNote: thresh/total can exceed 1 because s_interior and s_thresh are signed\n');
fprintf('time series and may partially cancel in s_total. Therefore thresh/total is\n');
fprintf('a relative RMS magnitude, not a percentage contribution.\n');

% =========================================================================
% 4b. PRIMARY SUMMARY TABLE (10s full window, detrend=ON, all mice)
% =========================================================================
% This is the main table for the paper. All five mice, 10s full window,
% detrend on. Includes mean and SEM across mice.

fprintf('\n=== PRIMARY ANALYSIS TABLE ===\n');
fprintf('Window: 10 s full,  detrend: ON,  n_mice = %d\n\n', n_mice);

wi_primary = find(win_sec_list == 5, 1);   % 5s half = 10s full
if isempty(wi_primary)
    fprintf('  (10s full window not found in win_sec_list; skipping primary table)\n');
else
    fprintf('%-12s  %-18s  %-18s  %-18s  %-18s  %-8s\n', ...
            'threshold', 'mean_thr/int', 'SEM_thr/int', 'mean_thr/tot', 'SEM_thr/tot', 'n_mice');
    for ic = 1:n_c
        ri_vals = ratio_int_all(:, wi_primary, di_primary, ic);
        rt_vals = ratio_tot_all(:, wi_primary, di_primary, ic);
        n_valid = sum(~isnan(ri_vals));
        fprintf('%-12s  %-18.3f  %-18.3f  %-18.3f  %-18.3f  %-8d\n', ...
            sprintf('%.0f%%', 100*c_fractions(ic)), ...
            nanmean(ri_vals), nanstd(ri_vals)/sqrt(n_valid), ...
            nanmean(rt_vals), nanstd(rt_vals)/sqrt(n_valid), n_valid);
    end
end

% =========================================================================
% 4c. LONG-RECORDINGS SENSITIVITY TABLE (M1-M3 only, all three window sizes)
% =========================================================================
% M1-M3 have 109.2s recordings; M4-M5 only 27.0s.
% This table prevents reviewers from objecting that short recordings
% distort longer-window estimates.

long_mice = ismember(mouse_ids, [1 2 3]);   % logical mask
fprintf('\n=== LONG-RECORDINGS SENSITIVITY (M1-M3 only, detrend=ON) ===\n\n');
fprintf('%-12s', 'threshold');
for wi_s = 1:n_wins_s
    label = sprintf('win=%.0fs', 2*win_sec_list(wi_s));
    fprintf('  %-16s  %-16s', [label ' mean_ri'], [label ' SEM_ri']);
end
fprintf('\n');

for ic = 1:n_c
    fprintf('%-12s', sprintf('%.0f%%', 100*c_fractions(ic)));
    for wi_s = 1:n_wins_s
        ri_long = ratio_int_all(long_mice, wi_s, di_primary, ic);
        n_valid = sum(~isnan(ri_long));
        if n_valid > 0
            fprintf('  %-16.3f  %-16.3f', nanmean(ri_long), nanstd(ri_long)/sqrt(n_valid));
        else
            fprintf('  %-16s  %-16s', 'NaN', 'NaN');
        end
    end
    fprintf('\n');
end

% =========================================================================
% 4d. SAVE RESULTS TO DISK
% =========================================================================

results_file = 'empirical_thresholded_entropy_results.mat';
save(results_file, ...
    'ratio_int_all', 'ratio_tot_all', 'rmse_all', 'rel_err_all', ...
    'mouse_ids', 'win_sec_list', 'detrend_list', 'c_fractions', ...
    'fig_rho_saved', 'fig_LHS_norm', 'fig_s_interior', 'fig_s_thresh', ...
    'fig_t_int', 'fig_t_win_sec', 'fig_c_values', 'fig_pc1_c', 'fig_pc2_c');
fprintf('\nResults saved to: %s\n', results_file);

% Write primary table to CSV
if ~isempty(wi_primary)
    csv_file = 'empirical_primary_table.csv';
    fid = fopen(csv_file, 'w');
    fprintf(fid, 'threshold_pct,mean_thr_int,SEM_thr_int,mean_thr_tot,SEM_thr_tot,n_mice\n');
    for ic = 1:n_c
        ri_vals = ratio_int_all(:, wi_primary, di_primary, ic);
        rt_vals = ratio_tot_all(:, wi_primary, di_primary, ic);
        n_valid = sum(~isnan(ri_vals));
        fprintf(fid, '%.0f,%.4f,%.4f,%.4f,%.4f,%d\n', ...
            100*c_fractions(ic), ...
            nanmean(ri_vals), nanstd(ri_vals)/sqrt(n_valid), ...
            nanmean(rt_vals), nanstd(rt_vals)/sqrt(n_valid), n_valid);
    end
    fclose(fid);
    fprintf('Primary table saved to: %s\n', csv_file);
end

% Write long-recording sensitivity table to CSV (M1-M3 only, detrend=ON)
sens_file = 'empirical_long_recording_sensitivity.csv';
fid = fopen(sens_file, 'w');
% Header: one mean/SEM pair per window size
hdr = 'threshold_pct';
for wi_s = 1:n_wins_s
    wlabel = sprintf('%.0fs', 2*win_sec_list(wi_s));
    hdr = [hdr sprintf(',mean_thr_int_%s,SEM_thr_int_%s', wlabel, wlabel)]; %#ok<AGROW>
end
fprintf(fid, '%s\n', hdr);
for ic = 1:n_c
    row = sprintf('%.0f', 100*c_fractions(ic));
    for wi_s = 1:n_wins_s
        ri_long = ratio_int_all(long_mice, wi_s, di_primary, ic);
        n_valid = sum(~isnan(ri_long));
        if n_valid > 0
            row = [row sprintf(',%.4f,%.4f', nanmean(ri_long), nanstd(ri_long)/sqrt(n_valid))]; %#ok<AGROW>
        else
            row = [row ',NaN,NaN']; %#ok<AGROW>
        end
    end
    fprintf(fid, '%s\n', row);
end
fclose(fid);
fprintf('Long-recording sensitivity table saved to: %s\n', sens_file);

% =========================================================================
% 4e. SUPPLEMENTARY: GROUP RMS RATIO BAR PLOT
% =========================================================================
% Group-level RMS ratios reported numerically in Results text.
% Bar plot saved as supplementary only.

if ~isempty(wi_primary)
    threshold_pcts = 100 * c_fractions;
    ri_means = zeros(1, n_c);
    ri_sems  = zeros(1, n_c);
    ri_all   = zeros(n_mice, n_c);

    for ic = 1:n_c
        ri_vals       = ratio_int_all(:, wi_primary, di_primary, ic);
        ri_all(:,ic)  = ri_vals;
        n_valid       = sum(~isnan(ri_vals));
        ri_means(ic)  = nanmean(ri_vals);
        ri_sems(ic)   = nanstd(ri_vals) / sqrt(n_valid);
    end

    fig_bar = figure('Name','Supplementary: group RMS ratios', ...
                     'Position',[200 200 520 450],'Color','w');

    col_bar  = [0.20 0.47 0.71];
    col_dot  = [0.10 0.10 0.10];
    jitter_w = 0.12;
    bar(1:n_c, ri_means, 0.55, 'FaceColor', col_bar, 'EdgeColor','k', ...
        'LineWidth',1.2,'FaceAlpha',0.75);
    hold on;
    errorbar(1:n_c, ri_means, ri_sems, ri_sems, 'k', 'LineStyle','none', ...
             'LineWidth',1.6,'CapSize',7);
    rng(0);
    for ic = 1:n_c
        for mi = 1:n_mice
            v = ri_all(mi,ic);
            if ~isnan(v)
                plot(ic+(rand-0.5)*jitter_w, v, 'o', 'MarkerSize',6, ...
                     'MarkerFaceColor',col_dot,'MarkerEdgeColor','w','LineWidth',0.8);
            end
        end
    end
    yline(1,'k--','LineWidth',1.3);
    set(gca,'XTick',1:n_c, ...
            'XTickLabel',arrayfun(@(p)sprintf('%d%%',p),threshold_pcts,'UniformOutput',false), ...
            'FontSize',11,'Box','on','TickDir','out');
    xlabel('Density threshold (% of mean peak)','FontSize',12);
    ylabel('RMS(s_{thresh}) / RMS(s_{interior})','FontSize',12);
    title('Empirical moving-boundary contribution','FontSize',11,'FontWeight','bold');
    ylim([0,1.5]);  xlim([0.4, n_c+0.6]);
    text(n_c+0.45,1.04,'reference = 1','FontSize',9,'Color',[0.35 0.35 0.35], ...
         'HorizontalAlignment','right');

    exportgraphics(fig_bar,'supp_empirical_group_rms_ratios.png','Resolution',300);
    exportgraphics(fig_bar,'supp_empirical_group_rms_ratios.pdf','ContentType','vector');
    fprintf('Supplementary bar plot saved: supp_empirical_group_rms_ratios.png/.pdf\n');

    % Save underlying data CSVs
    fid = fopen('fig2_empirical_moving_boundary_data.csv','w');
    fprintf(fid,'mouse_id,threshold_pct,thr_int_ratio\n');
    for mi = 1:n_mice
        for ic = 1:n_c
            fprintf(fid,'%d,%.0f,%.4f\n',mouse_ids(mi),threshold_pcts(ic),ri_all(mi,ic));
        end
    end
    fclose(fid);
    fid = fopen('fig2_empirical_moving_boundary_summary.csv','w');
    fprintf(fid,'threshold_pct,mean_thr_int,SEM_thr_int,n_mice\n');
    for ic = 1:n_c
        n_valid = sum(~isnan(ri_all(:,ic)));
        fprintf(fid,'%.0f,%.4f,%.4f,%d\n',threshold_pcts(ic),ri_means(ic),ri_sems(ic),n_valid);
    end
    fclose(fid);
    fprintf('Group data CSVs saved: fig2_empirical_moving_boundary_data/summary.csv\n');
end

% =========================================================================
% 5. FIGURE 2: EMPIRICAL THRESHOLDED ENTROPY DECOMPOSITION  (main figure)
% =========================================================================
% Three-panel representative decomposition for the figure mouse (M3, 30s window).
%   A: fixed density-threshold contours in PC state space at four time windows
%   B: measured total entropy-rate density vs reconstruction (s_interior + s_thresh)
%   C: separable components (s_interior and threshold-boundary term)

if isempty(fig_rho_saved)
    warning('Figure-mouse data not found; skipping Fig. 2.');
else

ic_pub = fig_ic_pub;
c_pub  = fig_c_values(ic_pub);

win_targets      = round(linspace(1, size(fig_rho_saved,3), 4));
grey_vals        = linspace(0.10, 0.72, 4);
contour_cmap_emp = repmat(grey_vals', 1, 3);

ftsz_label = 11;  ftsz_title = 11;  ftsz_tick = 9;  ftsz_leg = 9;
lw_main    = 2.0;   % slightly thicker for publication clarity
col_total    = [0.00 0.00 0.00];
col_pred     = [0.84 0.10 0.11];
col_interior = [0.12 0.47 0.71];
col_thresh   = [0.50 0.00 0.50];
t_range_sec  = [fig_t_int(1), fig_t_int(end)];

fig2 = figure('Name', sprintf('Fig. 2: Empirical thresholded entropy decomposition (M%d)', fig_mouse_id), ...
              'Position', [60 60 1200 520], 'Color', 'w');

% --- Panel A: density-threshold contours at 4 time windows ---
ax_a = axes('Position', [0.05, 0.13, 0.30, 0.74]);
hold on;
h_leg_emp   = gobjects(4,1);
leg_lab_emp = cell(4,1);
for kp = 1:4
    wi    = win_targets(kp);
    rho_w = fig_rho_saved(:,:,wi);
    if max(rho_w(:)) > c_pub
        [~, hh] = contour(fig_pc1_c, fig_pc2_c, rho_w, [c_pub c_pub], ...
                          'LineColor', contour_cmap_emp(kp,:), 'LineWidth', 2.2);
        h_leg_emp(kp) = hh;
    end
    leg_lab_emp{kp} = sprintf('t = %.0f s', fig_t_win_sec(wi));
end
xlabel('PC1', 'FontSize', ftsz_label);
ylabel('PC2', 'FontSize', ftsz_label);
title({'Fixed density threshold in PC state space', ...
       sprintf('M%d — contours: rho-hat(z,t) = c', fig_mouse_id)}, ...
      'FontSize', ftsz_title, 'FontWeight', 'bold');
set(ax_a, 'FontSize', ftsz_tick, 'Box', 'on', 'Color', 'w', ...
          'XColor', 'k', 'YColor', 'k', 'GridColor', [0.85 0.85 0.85]);
grid on;
valid_h = arrayfun(@(h) ishandle(h) && h ~= 0, h_leg_emp);
if any(valid_h)
    legend(h_leg_emp(valid_h), leg_lab_emp(valid_h), 'FontSize', ftsz_leg, 'Location', 'best');
end
annotation('textbox', [0.03, 0.90, 0.04, 0.07], ...
    'String', 'A', 'FontSize', 14, 'FontWeight', 'bold', 'EdgeColor', 'none');

% --- Panel B: measured total vs reconstruction ---
b_left = 0.42;  b_w = 0.55;
ax_b = axes('Position', [b_left, 0.42, b_w, 0.46]);
h_tot  = plot(fig_t_int, fig_LHS_norm(ic_pub,:), '-',  'Color', col_total,    'LineWidth', lw_main);
hold on;
h_pred = plot(fig_t_int, fig_s_interior(ic_pub,:) + fig_s_thresh(ic_pub,:), ...
              '--', 'Color', col_pred, 'LineWidth', lw_main);
ylabel('Entropy-rate density', 'FontSize', ftsz_label);
title(sprintf('Entropy-rate decomposition  (M%d, full win = %.0f s, detrend = %s)', ...
              fig_mouse_id, 2*fig_win_sec, mat2str(fig_detrend)), ...
      'FontSize', ftsz_title, 'FontWeight', 'bold');
legend([h_tot, h_pred], {'Measured total', 'Interior + threshold'}, ...
       'FontSize', ftsz_leg, 'Location', 'northeast');
set(ax_b, 'XTickLabel', [], 'FontSize', ftsz_tick, 'Box', 'on', 'YScale', 'linear');
grid on;  xlim(t_range_sec);

annotation('textbox', [b_left-0.03, 0.90, 0.04, 0.07], ...
    'String', 'B', 'FontSize', 14, 'FontWeight', 'bold', 'EdgeColor', 'none');

% --- Panel C: separable components ---
ax_c = axes('Position', [b_left, 0.13, b_w, 0.23]);
h_int = plot(fig_t_int, fig_s_interior(ic_pub,:), '-', 'Color', col_interior, 'LineWidth', lw_main);
hold on;
h_thr = plot(fig_t_int, fig_s_thresh(ic_pub,:),   '-', 'Color', col_thresh,   'LineWidth', lw_main);
xlabel('Time (s)', 'FontSize', ftsz_label);
ylabel('Component value', 'FontSize', ftsz_label);
title('Separable contributions', 'FontSize', ftsz_title, 'FontWeight', 'bold');
legend([h_int, h_thr], {'Interior term', 'Threshold-boundary term'}, ...
       'FontSize', ftsz_leg, 'Location', 'northeast');
set(ax_c, 'FontSize', ftsz_tick, 'Box', 'on');
grid on;  xlim(t_range_sec);

annotation('textbox', [b_left-0.03, 0.39, 0.04, 0.07], ...
    'String', 'C', 'FontSize', 14, 'FontWeight', 'bold', 'EdgeColor', 'none');

% Export Fig. 2
exportgraphics(fig2, 'fig2_empirical_thresholded_entropy_decomposition.png', 'Resolution', 300);
exportgraphics(fig2, 'fig2_empirical_thresholded_entropy_decomposition.pdf', 'ContentType', 'vector');
fprintf('Fig. 2 saved: fig2_empirical_thresholded_entropy_decomposition.png/.pdf\n');

end % figure block

fprintf('\nDone.\n');

% =========================================================================
% HELPER FUNCTIONS
% =========================================================================

function [rho, frac_outside] = estimate_density_2d(x1, x2, x1_edges, x2_edges, dv, smooth_sigma)
% Estimate 2D probability density over PC1-PC2 state space.
% histcounts2(y,x,...) orientation: rows = pc2, columns = pc1.
    N_total  = length(x1);
    in_grid  = x1 >= x1_edges(1) & x1 <= x1_edges(end) & ...
               x2 >= x2_edges(1) & x2 <= x2_edges(end);
    frac_outside = sum(~in_grid) / N_total;
    counts = histcounts2(x2(in_grid), x1(in_grid), x2_edges, x1_edges);
    if smooth_sigma > 0
        counts = gaussian_smooth_2d(counts, smooth_sigma);
    end
    total = sum(counts(:)) * dv;
    if total > 0, rho = counts / total; else, rho = counts; end
end

function out = gaussian_smooth_2d(img, sigma)
% Separable Gaussian smoothing (no toolbox required).
    half_w = ceil(3*sigma);
    kx = -half_w:half_w;
    kernel = exp(-0.5*(kx/sigma).^2);  kernel = kernel/sum(kernel);
    out = conv2(conv2(double(img), kernel, 'same'), kernel', 'same');
end

function cd_out = central_diff(f, dt)
% Central finite differences at interior points.
    cd_out = (f(3:end) - f(1:end-2)) / (2*dt);
end