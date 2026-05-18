% Synthetic validation of the Reynolds moving-boundary identity for a
% density-thresholded phase-space region:
%
%   dS/dt = int_{R(t)} d_t sigma dv  +  sigma_dR * dV/dt
%
% where:
%   rho(x,t)   : probability density over state space
%   sigma(x,t) = -rho * log(rho)  : entropy density
%   R(t)       = { x : rho(x,t) > c }  : thresholded region
%   sigma_dR   = -c * log(c)  : entropy density on boundary (constant
%                               because rho = c everywhere on dR(t))
%   V(t)       = int_{R(t)} dv  : thresholded volume
%   S(t)       = int_{R(t)} sigma dv  : thresholded entropy
%
% The identity is evaluated using the smoothed empirical density
% rho_hat(x,t), estimated by histogramming particles and applying Gaussian
% smoothing. The validation therefore tests whether the Reynolds correction
% holds for the estimated density field used in analysis, rather than for
% the exact Fokker-Planck density. The identity is mathematically exact
% for any smooth field; what is tested here is whether it holds numerically
% under realistic estimation conditions.
%
% NOTE: This script validates the moving-boundary (Reynolds) identity only.
% It does NOT validate the full Fokker-Planck decomposition:
%
%   (1/V) dS/dt = Pi_bar - chi * j_bar + sigma_dR * d(log V)/dt
%
% That decomposition requires a consistent Fokker-Planck discretisation
% of entropy production Pi and entropy current J, which is not attempted here.
%
% SYSTEM: 2D stochastic double-well
%   dx1 = (x1 - x1^3) dt + sqrt(2D) dW1
%   dx2 = -lambda*x2  dt + sqrt(2D) dW2
%   Potential: U = (1/4)(x1^2 - 1)^2 + (lambda/2)*x2^2
%   Wells at x1 = +/-1; noise-driven metastable dynamics.
%
% EXPECTED OUTPUT:
%   Relative error between LHS and RHS < 1% for all thresholds.
%   Agreement improves with larger N, appropriate smoothing, finer grid,
%   and smaller saved time step.
%
% DEPENDENCIES: Base MATLAB only. No toolboxes required.
%
% AUTHORS: Fagerholm & Brazdil (2025)
% REFERENCE: "Entropy dynamics in thresholded neural state space"

clear; clc; close all;
warning('off', 'stats:pca:ColRankDefX');  % suppress harmless PCA rank warning
rng(42);  % fix random seed for reproducibility

% =========================================================================
% 1. PARAMETERS
% =========================================================================

% SDE parameters
D      = 0.08;   % diffusion coefficient
lambda = 1;      % stiffness in x2 direction (controls well shape)
dt_sde = 1e-2;   % SDE integration time step (s)
T      = 10;     % total simulation time (s)
N      = 1e5;    % number of simulated particles

% Density estimation grid
n_grid = 150;            % grid points per dimension
x1_lim = [-3.5, 3.5];   % x1 axis limits
x2_lim = [-3.5, 3.5];   % x2 axis limits

% Density snapshots: save every save_every SDE steps
% (saved time step = dt_sde * save_every = 0.05 s)
save_every = 5;

% Gaussian smoothing bandwidth for density estimation (in grid cells).
% Smoothing is the most important parameter for reliable time derivatives.
% Increase toward 2.0 for noisier derivatives; decrease toward 1.0 for
% sharper contours at the cost of noisier derivatives.
smooth_sigma_bins = 1.5;

% Regularisation for log(rho): avoids log(0) in low-density cells.
% Does NOT affect sigma_dR = -c*log(c), which is exact since c > 0.
eps_reg = 1e-12;

% Quality control: minimum valid thresholded volume (as fraction of grid).
% Time points where V(t) falls below this are excluded from error metrics.
V_min_frac = 1e-3;

% Quality control: warn if more than this fraction of particles exit grid.
boundary_warn_frac = 1e-2;

% Density thresholds: fractions of mean peak density across all snapshots.
c_fractions = [0.05, 0.10, 0.20, 0.35];

% =========================================================================
% 2. GRID SETUP
% =========================================================================

x1_edges = linspace(x1_lim(1), x1_lim(2), n_grid + 1);
x2_edges = linspace(x2_lim(1), x2_lim(2), n_grid + 1);
dx = x1_edges(2) - x1_edges(1);
dy = x2_edges(2) - x2_edges(1);
dv = dx * dy;   % phase-space area element

% Grid cell centres
x1_c = 0.5 * (x1_edges(1:end-1) + x1_edges(2:end));
x2_c = 0.5 * (x2_edges(1:end-1) + x2_edges(2:end));

% meshgrid convention: X1(i,j) = x1_c(j), X2(i,j) = x2_c(i)
% rows index x2, columns index x1 — consistent with histcounts2 output
[X1, X2] = meshgrid(x1_c, x2_c);  %#ok<ASGLU>

total_grid_area = (x1_lim(2) - x1_lim(1)) * (x2_lim(2) - x2_lim(1));
V_min = V_min_frac * total_grid_area;

% =========================================================================
% 3. INITIAL CONDITIONS
% =========================================================================
% Particles initialised in a narrow Gaussian near the left well (x1 ~ -1).

x1 = -1 + 0.15 * randn(N, 1);
x2 =  0 + 0.15 * randn(N, 1);

% =========================================================================
% 4. SIMULATE SDE AND SAVE SMOOTHED DENSITY SNAPSHOTS
% =========================================================================
% Euler-Maruyama integration of the stochastic double-well SDE.
% At each saved time point, the particle density is estimated on the grid,
% spatially smoothed, and normalised to a probability density.

n_steps     = round(T / dt_sde);
n_saved_max = floor(n_steps / save_every) + 1;

t_saved      = zeros(1, n_saved_max);
rho_saved    = zeros(n_grid, n_grid, n_saved_max);
frac_outside = zeros(1, n_saved_max);

noise_scale = sqrt(2 * D * dt_sde);

% Snapshot at t = 0
[rho0, fout0]    = estimate_density(x1, x2, x1_edges, x2_edges, dv, smooth_sigma_bins);
rho_saved(:,:,1) = rho0;
frac_outside(1)  = fout0;
t_saved(1)       = 0;

fprintf('Simulating SDE: %d steps, N=%d particles...\n', n_steps, N);

save_idx = 1;
for step = 1:n_steps
    % Drift terms: f = -grad U, U = (1/4)(x1^2-1)^2 + (lambda/2)*x2^2
    f1 = x1 - x1.^3;
    f2 = -lambda * x2;

    % Euler-Maruyama update
    x1 = x1 + f1 * dt_sde + noise_scale * randn(N, 1);
    x2 = x2 + f2 * dt_sde + noise_scale * randn(N, 1);

    if mod(step, save_every) == 0
        save_idx             = save_idx + 1;
        t_saved(save_idx)    = step * dt_sde;
        [rho_k, fout_k]      = estimate_density(x1, x2, x1_edges, x2_edges, dv, smooth_sigma_bins);
        rho_saved(:,:,save_idx) = rho_k;
        frac_outside(save_idx)  = fout_k;
    end
end

fprintf('Simulation complete. %d snapshots saved.\n', save_idx);

% Trim arrays to actual number of saved snapshots
n_saved      = save_idx;
t_saved      = t_saved(1:n_saved);
rho_saved    = rho_saved(:,:,1:n_saved);
frac_outside = frac_outside(1:n_saved);
dt_saved     = t_saved(2) - t_saved(1);

% Boundary escape diagnostic
max_fout = max(frac_outside);
if max_fout > boundary_warn_frac
    fprintf('\nWARNING: up to %.2f%% of particles left the grid.\n', 100*max_fout);
    fprintf('  Density may be distorted at later times.\n');
    fprintf('  Consider enlarging x1_lim / x2_lim.\n\n');
else
    fprintf('Boundary escape: max %.3f%% (below %.1f%% warning threshold).\n', ...
            100*max_fout, 100*boundary_warn_frac);
end

% =========================================================================
% 5. COMPUTE ENTROPY DENSITY
% =========================================================================
% sigma = -rho * log(rho)
%
% Notes:
%   - Differential entropy density can be negative when rho > 1. This is
%     expected for well-localised distributions and is not an error.
%   - eps_reg avoids log(0) in near-zero cells. Inside R(t) where
%     rho > c >> eps_reg, this regularisation has negligible effect.

sigma_saved = zeros(n_grid, n_grid, n_saved);
for k = 1:n_saved
    rho_k = rho_saved(:,:,k);
    sigma_saved(:,:,k) = -rho_k .* log(rho_k + eps_reg);
end

% =========================================================================
% 6. SET THRESHOLD VALUES
% =========================================================================
% Thresholds set as fixed fractions of the mean peak density across all
% snapshots. This makes thresholds comparable across time and ensures each
% threshold defines a non-empty region for most of the simulation.

peak_rho = zeros(1, n_saved);
for k = 1:n_saved
    pk = rho_saved(:,:,k);
    peak_rho(k) = max(pk(:));
end
mean_peak = mean(peak_rho);
c_values  = c_fractions * mean_peak;

fprintf('\nMean peak density: %.4f\n', mean_peak);
fprintf('Threshold c values:\n');
for ic = 1:length(c_values)
    fprintf('  c = %.5f  (%.0f%% of mean peak)\n', c_values(ic), 100*c_fractions(ic));
end

% Warn if any threshold exceeds peak density for many time points
for ic = 1:length(c_values)
    n_above = sum(c_values(ic) > peak_rho);
    if n_above > 0.1 * n_saved
        fprintf('  WARNING: c=%.5f exceeds peak density at %d/%d time points.\n', ...
                c_values(ic), n_above, n_saved);
    end
end

% =========================================================================
% 7. COMPUTE ENTROPY BALANCE
% =========================================================================
% The Reynolds identity is evaluated at interior time points only, using
% central finite differences (indices 2 .. n_saved-1).
%
% For each threshold c:
%   LHS(t) = dS/dt                              (direct time derivative)
%   RHS(t) = int_{R(t)} d_t sigma dv
%             + sigma_dR * dV/dt               (Reynolds decomposition)
%
% Volume-normalised versions divide both sides by V(t).

n_c   = length(c_values);
n_int = n_saved - 2;
t_int = t_saved(2:end-1);

% Preallocate
S_all   = zeros(n_c, n_saved);
V_all   = zeros(n_c, n_saved);
A_all   = zeros(n_c, n_saved);
chi_all = zeros(n_c, n_saved);

LHS          = zeros(n_c, n_int);
RHS          = zeros(n_c, n_int);
LHS_norm     = zeros(n_c, n_int);
RHS_norm     = zeros(n_c, n_int);
RHS_int_term = zeros(n_c, n_int);   % (1/V) int d_t sigma dv
RHS_vol_term = zeros(n_c, n_int);   % sigma_dR * d(logV)/dt
valid_mask   = true(n_c, n_int);

fprintf('\nComputing entropy balance...\n');

for ic = 1:n_c

    c = c_values(ic);

    % Boundary entropy density (exact; no regularisation needed since c > 0)
    sigma_dR = -c * log(c);

    % S(t), V(t), A(t) at every snapshot
    for k = 1:n_saved
        rho_k   = rho_saved(:,:,k);
        sigma_k = sigma_saved(:,:,k);
        mask    = rho_k > c;

        V_all(ic,k) = sum(mask(:)) * dv;
        S_all(ic,k) = sum(sigma_k(mask)) * dv;
        A_all(ic,k) = contour_length(rho_k, c, x1_c, x2_c);
    end

    chi_all(ic,:) = A_all(ic,:) ./ max(V_all(ic,:), eps_reg);

    % Central-difference time derivatives at interior points
    dS_dt    = central_diff(S_all(ic,:),                 dt_saved);
    dV_dt    = central_diff(V_all(ic,:),                 dt_saved);
    dlogV_dt = central_diff(log(V_all(ic,:) + eps_reg),  dt_saved);

    % Interior term: (1/V) int_{R(t)} d_t sigma dv
    % Mask evaluated at central time point — correct Reynolds discretisation.
    int_dt_sigma = zeros(1, n_int);
    for ki = 1:n_int
        k        = ki + 1;
        dt_sigma = (sigma_saved(:,:,k+1) - sigma_saved(:,:,k-1)) / (2*dt_saved);
        mask_k   = rho_saved(:,:,k) > c;
        int_dt_sigma(ki) = sum(dt_sigma(mask_k)) * dv;
    end

    % Assemble LHS and RHS
    LHS(ic,:) = dS_dt;
    RHS(ic,:) = int_dt_sigma + sigma_dR * dV_dt;

    V_int = V_all(ic, 2:end-1);

    LHS_norm(ic,:)     = dS_dt        ./ max(V_int, eps_reg);
    RHS_norm(ic,:)     = int_dt_sigma ./ max(V_int, eps_reg) + sigma_dR * dlogV_dt;
    RHS_int_term(ic,:) = int_dt_sigma ./ max(V_int, eps_reg);
    RHS_vol_term(ic,:) = sigma_dR * dlogV_dt;

    % Validity mask: exclude points where region is too small or contour absent
    A_int        = A_all(ic, 2:end-1);
    n_mask_cells = zeros(1, n_int);
    for ki = 1:n_int
        mk = rho_saved(:,:,ki+1) > c;
        n_mask_cells(ki) = sum(mk(:));
    end
    valid_mask(ic,:) = (V_int > V_min) & (A_int > 0) & (n_mask_cells > 0);

    n_valid = sum(valid_mask(ic,:));
    n_empty = sum(n_mask_cells == 0);
    fprintf('  c=%.5f: %d/%d interior points valid  (%d empty mask)\n', ...
            c, n_valid, n_int, n_empty);
end

% =========================================================================
% 8. VALIDATION ERROR TABLE
% =========================================================================
% Reports RMSE and relative error between measured and predicted entropy
% rates for each threshold. Also reports RMS signal magnitudes for
% interpreting relative errors when the signal is near zero.

fprintf('\n--- Reynolds identity validation errors (valid time points only) ---\n');
fprintf('%-8s  %-6s  %-10s  %-8s  %-10s  %-8s  %-10s  %-10s  %-10s  %-10s\n', ...
    'c','n_val','RMSE','RelErr','RMSE_norm','RelErr_n', ...
    'RMS(LHS)','RMS(int)','RMS(vol)','RMS(RHS)');

for ic = 1:n_c
    c  = c_values(ic);
    vm = valid_mask(ic,:);

    if sum(vm) < 3
        fprintf('%-8.5f  too few valid points\n', c);
        continue;
    end

    lhs_v  = LHS(ic,vm);       rhs_v  = RHS(ic,vm);
    lhsn_v = LHS_norm(ic,vm);  rhsn_v = RHS_norm(ic,vm);
    int_v  = RHS_int_term(ic,vm);
    vol_v  = RHS_vol_term(ic,vm);

    rmse_raw  = sqrt(mean((lhs_v  - rhs_v ).^2));
    rmse_norm = sqrt(mean((lhsn_v - rhsn_v).^2));
    rel_raw   = rmse_raw  / (sqrt(mean(lhs_v.^2))  + eps_reg);
    rel_norm  = rmse_norm / (sqrt(mean(lhsn_v.^2)) + eps_reg);

    rms_lhs = sqrt(mean(lhsn_v.^2));
    rms_int = sqrt(mean(int_v.^2));
    rms_vol = sqrt(mean(vol_v.^2));
    rms_rhs = sqrt(mean(rhsn_v.^2));

    fprintf('%-8.5f  %-6d  %-10.2e  %-8.4f  %-10.2e  %-8.4f  %-10.2e  %-10.2e  %-10.2e  %-10.2e\n', ...
        c, sum(vm), rmse_raw, rel_raw, rmse_norm, rel_norm, ...
        rms_lhs, rms_int, rms_vol, rms_rhs);
end

fprintf('\nNote: large relative errors at small RMS(LHS) indicate near-zero\n');
fprintf('signal, not a failure of the identity.\n');

% =========================================================================
% 9. PUBLICATION FIGURE (Fig. 1)
% =========================================================================
% Three-panel figure saved as fig1_synthetic_thresholded_entropy.png/pdf
%
%   A: Threshold contours overlaid at four time points, showing that a
%      fixed threshold c defines a time-dependent region R(t).
%
%   B: Measured total entropy-rate density vs Reynolds reconstruction
%      (interior + boundary-motion terms).
%
%   C: Separable interior and boundary-motion components.
%
% Representative threshold: c_values(2) = 10% of mean peak density.

ic_pub = 2;
c_pub  = c_values(ic_pub);

s_total    = LHS_norm(ic_pub,:);        % (1/V) dS/dt — directly measured
s_interior = RHS_int_term(ic_pub,:);    % interior entropy-density change
s_thresh   = RHS_vol_term(ic_pub,:);    % boundary-motion term
s_pred     = s_interior + s_thresh;     % Reynolds reconstruction

t_range = [t_int(1), t_int(end)];

% Style constants
ftsz_label = 11;  ftsz_title = 11;  ftsz_tick = 9;  ftsz_leg = 9;
lw_main = 1.8;

col_total    = [0.00 0.00 0.00];   % black  — measured total
col_pred     = [0.84 0.10 0.11];   % red    — reconstruction
col_interior = [0.12 0.47 0.71];   % blue   — interior term
col_thresh   = [0.50 0.00 0.50];   % purple — boundary-motion term

fig1 = figure('Name','Fig. 1: Synthetic validation', ...
              'Position',[60 60 1150 500],'Color','w');

% --- Panel A: threshold contours at four time points ---
t_contour_targets = [0, 0.5, 1.0, 2.0];
k_contour  = arrayfun(@(tt) find_nearest_idx(t_saved, tt), t_contour_targets);
n_contours = length(k_contour);

grey_vals    = linspace(0.10, 0.72, n_contours);   % dark=early, light=late
contour_cmap = repmat(grey_vals', 1, 3);

ax_a = axes('Position', [0.05, 0.12, 0.36, 0.76]);
hold on;

h_leg = gobjects(n_contours, 1);
for kp = 1:n_contours
    k     = k_contour(kp);
    rho_k = rho_saved(:,:,k);
    if max(rho_k(:)) > c_pub
        [~, hh] = contour(x1_c, x2_c, rho_k, [c_pub c_pub], ...
                          'LineColor', contour_cmap(kp,:), 'LineWidth', 2.2);
        h_leg(kp) = hh;
    end
end

ax_a.XLim = [-1.55, -0.35];
ax_a.YLim = [-0.72,  0.72];
xlabel('x_1', 'FontSize', ftsz_label);
ylabel('x_2', 'FontSize', ftsz_label);
title({'Fixed threshold, moving boundary', ...
       sprintf('rho-hat(x,t) = c = %.3f  at each time', c_pub)}, ...
      'FontSize', ftsz_title, 'FontWeight', 'bold');
set(ax_a, 'FontSize', ftsz_tick, 'Box', 'on', 'Color', 'w', ...
          'XColor', 'k', 'YColor', 'k', 'GridColor', [0.85 0.85 0.85]);
grid on;

leg_labels = arrayfun(@(tt) sprintf('t = %.1f', tt), ...
                      t_contour_targets, 'UniformOutput', false);
legend(h_leg, leg_labels, 'FontSize', ftsz_leg, 'Location', 'southeast');

annotation('textbox', [0.03, 0.90, 0.04, 0.07], ...
    'String', 'A', 'FontSize', 14, 'FontWeight', 'bold', 'EdgeColor', 'none');

% --- Panel B: measured total vs reconstruction ---
b_left    = 0.50;  b_w       = 0.46;
b_top_bot = 0.40;  b_top_h   = 0.48;
b_bot_bot = 0.12;  b_bot_h   = 0.22;

ax_b_top = axes('Position', [b_left, b_top_bot, b_w, b_top_h]);
h_total = plot(t_int, s_total, '-',  'Color', col_total, 'LineWidth', lw_main);
hold on;
h_pred  = plot(t_int, s_pred,  '--', 'Color', col_pred,  'LineWidth', lw_main);
ylabel('Entropy-rate density', 'FontSize', ftsz_label);
title('Entropy-rate reconstruction', 'FontSize', ftsz_title, 'FontWeight', 'bold');
legend([h_total, h_pred], {'Measured total', 'Interior + threshold'}, ...
       'FontSize', ftsz_leg, 'Location', 'northeast');
set(ax_b_top, 'XTickLabel', [], 'FontSize', ftsz_tick, 'Box', 'on');
grid on;
xlim([0 1]);

annotation('textbox', [b_left-0.03, 0.90, 0.04, 0.07], ...
    'String', 'B', 'FontSize', 14, 'FontWeight', 'bold', 'EdgeColor', 'none');

% --- Panel C: separable components ---
ax_b_bot = axes('Position', [b_left, b_bot_bot, b_w, b_bot_h]);
h_int = plot(t_int, s_interior, '-', 'Color', col_interior, 'LineWidth', lw_main);
hold on;
h_thr = plot(t_int, s_thresh,   '-', 'Color', col_thresh,   'LineWidth', lw_main);
xlabel('t',               'FontSize', ftsz_label);
ylabel('Component value', 'FontSize', ftsz_label);
title('Separable contributions', 'FontSize', ftsz_title, 'FontWeight', 'bold');
legend([h_int, h_thr], {'Interior term', 'Threshold term'}, ...
       'FontSize', ftsz_leg, 'Location', 'northeast');
set(ax_b_bot, 'FontSize', ftsz_tick, 'Box', 'on');
grid on;
xlim([0 1]);

annotation('textbox', [b_left-0.03, 0.38, 0.04, 0.07], ...
    'String', 'C', 'FontSize', 14, 'FontWeight', 'bold', 'EdgeColor', 'none');

% Save figure
exportgraphics(fig1, 'fig1_synthetic_thresholded_entropy.png', 'Resolution', 300);
exportgraphics(fig1, 'fig1_synthetic_thresholded_entropy.pdf', 'ContentType', 'vector');
fprintf('\nFigure saved: fig1_synthetic_thresholded_entropy.png/.pdf\n');
fprintf('\nDone.\n');

% =========================================================================
% 10. CONVERGENCE CHECK (optional)
% =========================================================================
% Runs validation across multiple (N, n_grid, smooth_sigma) settings to
% confirm agreement improves with better estimation parameters.
% Set run_convergence = true to enable (increases runtime substantially).

run_convergence = false;

if run_convergence
    fprintf('\n--- Convergence check ---\n');

    N_list     = [50000, 100000];
    grid_list  = [100, 150, 200];
    sigma_list = [1.0, 1.5, 2.0];

    c_conv        = c_values(2);   % 10% threshold
    sigma_dR_conv = -c_conv * log(c_conv);

    fprintf('%-8s  %-8s  %-8s  %-10s  %-10s\n', ...
            'N','n_grid','sigma','RMSE_norm','RelErr_n');

    for Nc = N_list
        for ngc = grid_list
            for sc = sigma_list
                [rmse_c, rel_c] = convergence_run( ...
                    Nc, ngc, sc, c_conv, sigma_dR_conv, ...
                    D, lambda, dt_sde, T, save_every, eps_reg, V_min_frac);
                fprintf('%-8d  %-8d  %-8.1f  %-10.2e  %-10.4f\n', ...
                        Nc, ngc, sc, rmse_c, rel_c);
            end
        end
    end
end

% =========================================================================
% HELPER FUNCTIONS
% =========================================================================

function [rho, frac_outside] = estimate_density(x1, x2, x1_edges, x2_edges, dv, smooth_sigma)
% ESTIMATE_DENSITY  Smoothed 2D probability density from particle positions.
%
%   Steps: (1) histogram onto grid, (2) Gaussian smoothing, (3) normalise.
%   smooth_sigma: kernel SD in grid cells (0 = no smoothing).
%   Output rho has rows = x2, columns = x1 (matches meshgrid convention).

    N_total      = length(x1);
    in_grid      = x1 >= x1_edges(1) & x1 <= x1_edges(end) & ...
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
% GAUSSIAN_SMOOTH_2D  Separable Gaussian smoothing via two conv2 passes.
%   sigma: SD in grid cells. Kernel truncated at 3*sigma.

    half_w = ceil(3 * sigma);
    kx     = -half_w : half_w;
    kernel = exp(-0.5 * (kx / sigma).^2);
    kernel = kernel / sum(kernel);
    out    = conv2(conv2(double(img), kernel, 'same'), kernel', 'same');
end

function cd_out = central_diff(f, dt)
% CENTRAL_DIFF  Central finite differences at interior points.
%   Returns row vector of length(f)-2: (f(3:end)-f(1:end-2))/(2*dt).

    cd_out = (f(3:end) - f(1:end-2)) / (2 * dt);
end

function L = contour_length(rho, c, x1_c, x2_c)
% CONTOUR_LENGTH  Total arc length of level set rho=c on a 2D grid.
%   Uses contourc (no toolbox). Returns 0 if level set is absent.

    L = 0;
    C = contourc(x1_c, x2_c, rho, [c c]);
    if isempty(C), return; end

    col = 1;
    while col < size(C, 2)
        n_pts = C(2, col);
        if col + n_pts > size(C, 2), break; end
        seg_x = C(1, col+1 : col+n_pts);
        seg_y = C(2, col+1 : col+n_pts);
        L = L + sum(sqrt(diff(seg_x).^2 + diff(seg_y).^2));
        col = col + n_pts + 1;
    end
end

function [rmse_norm, rel_norm] = convergence_run( ...
        N, n_grid, smooth_sigma, c, sigma_dR, ...
        D, lambda, dt_sde, T, save_every, eps_reg, V_min_frac)
% CONVERGENCE_RUN  Validation at given (N, n_grid, smooth_sigma).
%   Returns normalised RMSE for the Reynolds identity. Used by Section 10.

    rng(42);

    x1_lim = [-3.5, 3.5];  x2_lim = [-3.5, 3.5];
    x1_edges = linspace(x1_lim(1), x1_lim(2), n_grid+1);
    x2_edges = linspace(x2_lim(1), x2_lim(2), n_grid+1);
    dv = (x1_edges(2)-x1_edges(1)) * (x2_edges(2)-x2_edges(1));
    x1_c = 0.5*(x1_edges(1:end-1)+x1_edges(2:end));
    x2_c = 0.5*(x2_edges(1:end-1)+x2_edges(2:end));
    V_min = V_min_frac * (x1_lim(2)-x1_lim(1)) * (x2_lim(2)-x2_lim(1));

    x1 = -1 + 0.15*randn(N,1);
    x2 =  0 + 0.15*randn(N,1);

    n_steps     = round(T/dt_sde);
    n_saved_max = floor(n_steps/save_every)+1;
    rho_s   = zeros(n_grid, n_grid, n_saved_max);
    sigma_s = zeros(n_grid, n_grid, n_saved_max);

    [rho0,~]       = estimate_density(x1,x2,x1_edges,x2_edges,dv,smooth_sigma);
    rho_s(:,:,1)   = rho0;
    sigma_s(:,:,1) = -rho0.*log(rho0+eps_reg);

    noise_scale = sqrt(2*D*dt_sde);
    si = 1;
    for step = 1:n_steps
        f1 = x1 - x1.^3;  f2 = -lambda*x2;
        x1 = x1 + f1*dt_sde + noise_scale*randn(N,1);
        x2 = x2 + f2*dt_sde + noise_scale*randn(N,1);
        if mod(step,save_every)==0
            si = si+1;
            [rk,~] = estimate_density(x1,x2,x1_edges,x2_edges,dv,smooth_sigma);
            rho_s(:,:,si)   = rk;
            sigma_s(:,:,si) = -rk.*log(rk+eps_reg);
        end
    end
    n_saved  = si;
    dt_saved = save_every*dt_sde;

    S_t = zeros(1,n_saved);  V_t = zeros(1,n_saved);
    for k = 1:n_saved
        mk = rho_s(:,:,k) > c;
        V_t(k) = sum(mk(:))*dv;
        tmp    = sigma_s(:,:,k) .* mk;
        S_t(k) = sum(tmp(:)) * dv;
    end

    n_int = n_saved-2;
    dS    = central_diff(S_t, dt_saved);
    dlogV = central_diff(log(V_t+eps_reg), dt_saved);
    dV    = central_diff(V_t, dt_saved);  %#ok<NASGU>

    int_dt_s = zeros(1,n_int);
    valid    = true(1,n_int);
    for ki = 1:n_int
        k  = ki+1;
        ds = (sigma_s(:,:,k+1)-sigma_s(:,:,k-1))/(2*dt_saved);
        mk = rho_s(:,:,k) > c;
        int_dt_s(ki) = sum(ds(mk))*dv;
        valid(ki)    = (V_t(k) > V_min) && (contour_length(rho_s(:,:,k),c,x1_c,x2_c) > 0);
    end

    V_int = V_t(2:end-1);
    lhs_n = dS ./ max(V_int, eps_reg);
    rhs_n = int_dt_s ./ max(V_int, eps_reg) + sigma_dR * dlogV;

    vm = valid;
    if sum(vm) < 3, rmse_norm = NaN; rel_norm = NaN; return; end
    rmse_norm = sqrt(mean((lhs_n(vm)-rhs_n(vm)).^2));
    rel_norm  = rmse_norm / (sqrt(mean(lhs_n(vm).^2)) + eps_reg);
end

function idx = find_nearest_idx(tvec, tval)
% FIND_NEAREST_IDX  Index of element of tvec nearest to tval.
    [~, idx] = min(abs(tvec - tval));
end
