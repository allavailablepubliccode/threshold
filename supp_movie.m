% make_supplementary_movie.m
%
% Supplementary movie: Reynolds moving-boundary entropy decomposition
% applied to empirical two-photon calcium imaging data.
%
% Three panels per frame:
%   A (left):   Raw two-photon fluorescence frame at the window centre.
%               Pixels outside labelled visual areas are greyed out.
%   B (centre): Probability density heatmap in 2D PC state space.
%               Black contour = threshold boundary R(t) (moving).
%               Outside R(t) shown as white.
%   C (right):  Two-line Reynolds decomposition building up over time.
%               Blue = s_interior (interior entropy-density change)
%               Red  = s_thresh   (boundary-motion term)
%
% OUTPUT: ~/Desktop/supp_movie_M{n}.mp4
%
% Run empirical_thresholded_entropy_v2.m first to verify the analysis.
% Parameters here must match that script exactly.
%
% DEPENDENCIES: MATLAB Statistics Toolbox (pca), base VideoWriter.
%
% AUTHORS: Fagerholm & Brazdil (2025)
% REFERENCE: “Entropy dynamics in thresholded neural state space”

clear; clc; close all;
warning('off', 'stats:pca:ColRankDefX');

% =========================================================================
% 1. PARAMETERS
% =========================================================================

data_dir  = fullfile(getenv('HOME'), '/Library/CloudStorage/Dropbox', 'Two_Photon');
movie_mouse_id  = 3;      % mouse to show (M3 recommended: long recording)
movie_win_sec   = 15;     % half-window in seconds (full = 30 s)
movie_c_frac    = 0.10;   % threshold fraction of mean peak density
movie_fps       = 15;     % output frame rate
do_detrend      = true;

% Must match empirical_thresholded_entropy_v2.m
K_pca             = 2;
fs                = 20;
step_sec          = 1;
smooth_sigma_bins = 2.0;
n_grid            = 60;
grid_pad          = 0.25;
grid_pct_lo       = 1;
grid_pct_hi       = 99;
eps_reg           = 1e-12;
V_min_frac        = 0.001;

% =========================================================================
% 2. LOAD AND PREPROCESS
% =========================================================================

fprintf('Loading M%d...\n', movie_mouse_id);
load(fullfile(data_dir, sprintf('M%d.mat', movie_mouse_id)));
[H, W, T] = size(movie);
HW = H * W;

fprintf('[%d x %d x %d],  %.1f s at %d Hz\n', H, W, T, T/fs, fs);

% Keep raw movie and map for Panel A (fluorescence display).
% Compute per-pixel mean for baseline subtraction.
movie_raw      = double(movie);                        % [H x W x T]
movie_mean     = mean(movie_raw, 3);                   % [H x W] mean frame
movie_dff      = movie_raw - movie_mean;               % dF baseline subtraction
map_display    = double(map);                          % [H x W] area labels (0 = outside)

% Colour limits for dF display: robust across all frames
dff_flat = movie_dff(:);
dff_lo   = prctile(dff_flat,  1);
dff_hi   = prctile(dff_flat, 99);

% Area label strings for annotation
area_labels  = {'AL','AM','LM','PM','RL','V1'};
area_colours = lines(6);   % one colour per area

Y_raw = reshape(movie, HW, T)';
map_flat = reshape(map, HW, 1);
Y_raw    = Y_raw(:, map_flat > 0);
col_var  = var(Y_raw, 0, 1);
Y_raw    = Y_raw(:, isfinite(col_var) & col_var > 0 & all(isfinite(Y_raw), 1));
fprintf('  Retained %d pixel/ROI features\n', size(Y_raw, 2));

Y = Y_raw;
if do_detrend
Y = detrend(Y, 'linear');
end
Y = (Y - mean(Y,1)) ./ (std(Y,0,1) + eps_reg);

[~, score_full, ~, ~, explained] = pca(Y, 'NumComponents', K_pca, 'Rows', 'complete');
X = score_full(:, 1:K_pca);
fprintf('  PC1: %.1f%%,  PC2: %.1f%%,  total: %.1f%%\n', explained(1), explained(2), sum(explained(1:2)));

% =========================================================================
% 3. DENSITY GRID
% =========================================================================

pc1_lo = prctile(X(:,1),grid_pct_lo);  pc1_hi = prctile(X(:,1),grid_pct_hi);
pc2_lo = prctile(X(:,2),grid_pct_lo);  pc2_hi = prctile(X(:,2),grid_pct_hi);
pad1 = (pc1_hi-pc1_lo)*grid_pad;       pad2 = (pc2_hi-pc2_lo)*grid_pad;
pc1_edges = linspace(pc1_lo-pad1, pc1_hi+pad1, n_grid+1);
pc2_edges = linspace(pc2_lo-pad2, pc2_hi+pad2, n_grid+1);
dpc1 = pc1_edges(2)-pc1_edges(1);      dpc2 = pc2_edges(2)-pc2_edges(1);
dv   = dpc1*dpc2;
pc1_c = 0.5*(pc1_edges(1:end-1)+pc1_edges(2:end));
pc2_c = 0.5*(pc2_edges(1:end-1)+pc2_edges(2:end));
V_min = V_min_frac * (pc1_edges(end)-pc1_edges(1)) * (pc2_edges(end)-pc2_edges(1));

% =========================================================================
% 4. SLIDING-WINDOW DENSITY ESTIMATION
% =========================================================================

win_half  = round(movie_win_sec * fs);
step_fr   = round(step_sec * fs);
t_centres = (win_half+1) : step_fr : (T-win_half);
n_wins    = length(t_centres);
t_win_sec = (t_centres-1) / fs;

fprintf('Computing %d sliding-window densities...\n', n_wins);

rho_s   = zeros(n_grid, n_grid, n_wins);
sigma_s = zeros(n_grid, n_grid, n_wins);

for w = 1:n_wins
tc   = t_centres(w);
idx  = (tc-win_half):(tc+win_half);
Xwin = X(idx,:);
rho_w = estimate_density_2d(Xwin(:,1), Xwin(:,2), ...
pc1_edges, pc2_edges, dv, smooth_sigma_bins);
rho_s(:,:,w)   = rho_w;
sigma_s(:,:,w) = -rho_w .* log(rho_w + eps_reg);
end
fprintf('  Done.\n');

% =========================================================================
% 5. ENTROPY BALANCE
% =========================================================================

peak_rho  = arrayfun(@(w) max(max(rho_s(:,:,w))), 1:n_wins);
mean_peak = mean(peak_rho);
c         = movie_c_frac * mean_peak;
sigma_dR  = -c * log(c);
fprintf('  c = %.5f  (%.0f%% of mean peak = %.5f)\n', c, 100*movie_c_frac, mean_peak);

V_t = zeros(1, n_wins);
S_t = zeros(1, n_wins);
for w = 1:n_wins
mask   = rho_s(:,:,w) > c;
V_t(w) = sum(mask(:)) * dv;
tmp    = sigma_s(:,:,w) .* mask;
S_t(w) = sum(tmp(:)) * dv;
end

dt_win   = t_win_sec(2) - t_win_sec(1);
n_int    = n_wins - 2;
t_int    = t_win_sec(2:end-1);
dS_dt    = central_diff(S_t, dt_win);
dlogV_dt = central_diff(log(V_t + eps_reg), dt_win);

int_dt_sig = zeros(1, n_int);
for ki = 1:n_int
w  = ki+1;
ds = (sigma_s(:,:,w+1) - sigma_s(:,:,w-1)) / (2*dt_win);
mk = rho_s(:,:,w) > c;
int_dt_sig(ki) = sum(ds(mk)) * dv;
end

V_int = V_t(2:end-1);
vm    = (V_int > V_min) & arrayfun(@(ki) sum(sum(rho_s(:,:,ki+1)>c))>0, 1:n_int);

s_interior = nan(1, n_int);
s_thresh   = nan(1, n_int);
s_interior(vm) = int_dt_sig(vm) ./ max(V_int(vm), eps_reg);
s_thresh(vm)   = sigma_dR * dlogV_dt(vm);

fprintf('  RMS(s_thresh)/RMS(s_interior) = %.3f\n', ...
sqrt(nanmean(s_thresh.^2)) / (sqrt(nanmean(s_interior.^2)) + eps_reg));

% =========================================================================
% 6. PLOT LIMITS
% =========================================================================

rho_max = max(peak_rho);

% Auto-crop Panel A: bounding box of non-negligible density + 8% padding
rho_thresh_crop = rho_max * 0.005;
any_density = any(rho_s > rho_thresh_crop, 3);
row_idx = find(any(any_density, 2));
col_idx = find(any(any_density, 1));

pc1_pad_crop = (pc1_c(col_idx(end)) - pc1_c(col_idx(1))) * 0.08;
pc2_pad_crop = (pc2_c(row_idx(end)) - pc2_c(row_idx(1))) * 0.08;

ax_a_xlim = [pc1_c(col_idx(1))-pc1_pad_crop,  pc1_c(col_idx(end))+pc1_pad_crop];
ax_a_ylim = [pc2_c(row_idx(1))-pc2_pad_crop,  pc2_c(row_idx(end))+pc2_pad_crop];

s_all = [s_interior, s_thresh];
s_lim = max(abs(s_all(isfinite(s_all)))) * 1.20;
if ~isfinite(s_lim) || s_lim == 0
s_lim = 1;
end

% Normalise signals to [0, 1] for display in Panel C.
% Shift so minimum = 0, then scale so maximum = 1.
% This makes the y-axis simply [0, 1] with ticks at 0 and 1.
s_int_min = nanmin(s_interior);  s_int_max = nanmax(s_interior);
s_thr_min = nanmin(s_thresh);    s_thr_max = nanmax(s_thresh);

s_interior_n = (s_interior - s_int_min) / max(s_int_max - s_int_min, eps_reg);
s_thresh_n   = (s_thresh   - s_thr_min) / max(s_thr_max - s_thr_min, eps_reg);
% NaN positions preserved automatically

% Use robust color limit so one high-density frame does not flatten the rest.
rho_color_max = prctile(rho_s(:), 99.5);
rho_color_max = max(rho_color_max, c * 1.5);

% =========================================================================
% 7. FIGURE AND VIDEO WRITER
% =========================================================================

fig = figure('Position', [30 30 1920 800], 'Color', 'w');

out_file = fullfile(getenv('HOME'), 'Desktop', sprintf('supp_movie_M%d.mp4', movie_mouse_id));
vw = VideoWriter(out_file, 'MPEG-4');
vw.FrameRate = movie_fps;
vw.Quality   = 95;
open(vw);
fprintf('Rendering %d frames -> %s\n', n_wins, out_file);

% Style
ftsz_title  = 18;
ftsz_label  = 17;
ftsz_tick   = 14;
ftsz_legend = 12;
ftsz_panel  = 24;
ftsz_super  = 15;

col_interior = [0.05 0.05 0.05];   % black
col_thresh   = [0.85 0.15 0.10];   % red
col_zero     = [0.70 0.70 0.70];
col_contour  = [0.05 0.05 0.05];

density_cmap = gray(256);   % greyscale for Panel B

% =========================================================================
% 8. RENDER LOOP
% =========================================================================

% =========================================================================
% 8. RENDER LOOP  —  2x2 layout
%   A (top-left):  raw fluorescence, NaN outside mask, colorbar right
%   B (top-right): density + boundary, cropped tight, colorbar right
%   C (bottom, full width): Reynolds decomposition time series
% =========================================================================

% Pre-compute NaN mask for Panel A: fluorescence outside ROI -> NaN
% Build a [H x W x T] stack where non-ROI pixels are NaN
nan_mask_2d = double(map_display == 0);  % 1 = outside, 0 = inside

% Tight crop for Panel B: bounding box across ALL thresholded windows
% Find the tightest PC1/PC2 range that contains the threshold contour
% at any time, then add 15% padding.
all_pc1_in = []; all_pc2_in = [];
for ww = 1:n_wins
    mk = rho_s(:,:,ww) > c;
    if ~any(mk(:)), continue; end
    [ri, ci] = find(mk);
    all_pc2_in = [all_pc2_in; pc2_c(ri)']; %#ok<AGROW>
    all_pc1_in = [all_pc1_in; pc1_c(ci)']; %#ok<AGROW>
end
if ~isempty(all_pc1_in)
    pb_pad1 = (max(all_pc1_in)-min(all_pc1_in))*0.05;
    pb_pad2 = (max(all_pc2_in)-min(all_pc2_in))*0.05;
    ax_b_xlim = [min(all_pc1_in)-pb_pad1, max(all_pc1_in)+pb_pad1];
    ax_b_ylim = [min(all_pc2_in)-pb_pad2, max(all_pc2_in)+pb_pad2];
else
    ax_b_xlim = ax_a_xlim;
    ax_b_ylim = ax_a_ylim;
end

% Layout constants  (normalised figure units)
%   top row:    y = 0.42 .. 0.93,  height = 0.51
%   bottom row: y = 0.06 .. 0.33,  height = 0.27
%   left col:   x = 0.05,  width = 0.38
%   right col:  x = 0.53,  width = 0.38
%   gap between rows is 0.09 — enough for C title + B xlabel to coexist
ax_top_bot  = 0.44;   ax_top_h = 0.50;
ax_bot_bot  = 0.10;   ax_bot_h = 0.25;
ax_left_x   = 0.05;   ax_right_x = 0.53;
ax_col_w    = 0.38;

for w = 1:n_wins
    clf(fig);
    set(fig, 'Color', 'w');

    rho_w  = rho_s(:,:,w);
    mask_w = rho_w > c;
    t_now  = t_win_sec(w);
    ki     = w - 1;

    % ------------------------------------------------------------------
    % Panel A  (top-left): raw fluorescence, normalised 0-1, white bg
    % ------------------------------------------------------------------
    ax_a = axes(fig, 'Position', [ax_left_x ax_top_bot ax_col_w ax_top_h]);

    tc_frame    = t_centres(w);
    raw_display = double(movie_dff(:, :, tc_frame));
    raw_display(nan_mask_2d == 1) = NaN;

    % Normalise dF to [0,1] for display
    raw_n = (raw_display - dff_lo) / (dff_hi - dff_lo);
    raw_n = max(0, min(1, raw_n));   % clamp
    raw_n(nan_mask_2d == 1) = NaN;  % restore NaN outside ROI

    h_img_a = imagesc(ax_a, raw_n, [0 1]);
    colormap(ax_a, gray(256));
    axis(ax_a, 'image');
    set(ax_a, 'YDir', 'normal', 'XTick', [], 'YTick', [], 'Color', 'w');

    % Make outside-ROI pixels fully transparent so the white axes
    % background shows through — same technique as Panel B.
    alpha_a = double(nan_mask_2d == 0);   % 1 = inside ROI, 0 = outside
    set(h_img_a, 'AlphaData', alpha_a);

    hold(ax_a, 'on');

    for ar = 1:6
        ar_mask = (map_display == ar);
        if ~any(ar_mask(:)), continue; end
        [rr, cc] = find(ar_mask);
        text(ax_a, mean(cc), mean(rr), area_labels{ar}, ...
             'Color', 'w', 'FontSize', ftsz_tick, 'FontWeight', 'bold', ...
             'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
             'Interpreter', 'none');
    end

    % No title
    cb_a = colorbar(ax_a, 'Location', 'eastoutside');
    cb_a.Label.String      = 'dF';
    cb_a.Label.FontSize    = ftsz_label - 2;
    cb_a.Label.FontWeight  = 'bold';
    cb_a.Label.Interpreter = 'none';
    cb_a.FontSize          = ftsz_tick - 1;
    cb_a.Ticks             = [0 1];
    cb_a.TickLabels        = {'0','1'};

    set(ax_a, 'FontSize', ftsz_tick, 'Box', 'on', 'LineWidth', 1.2, ...
              'XColor', [0.1 0.1 0.1], 'YColor', [0.1 0.1 0.1]);

    annotation(fig, 'textbox', [0.01 ax_top_bot+ax_top_h-0.02 0.04 0.05], ...
        'String', 'A', 'FontSize', ftsz_panel, 'FontWeight', 'bold', ...
        'EdgeColor', 'none', 'Color', 'k');

    % ------------------------------------------------------------------
    % Panel B  (top-right): probability density, normalised 0-1, grey
    % ------------------------------------------------------------------
    ax_b = axes(fig, 'Position', [ax_right_x ax_top_bot ax_col_w ax_top_h]);
    hold(ax_b, 'on');

    % Normalise density to [0,1] across the full recording range
    rho_display = rho_w;
    rho_display(~mask_w) = NaN;
    rho_n = (rho_display - c) / max(rho_color_max - c, eps_reg);
    rho_n = max(0, min(1, rho_n));
    rho_n(~mask_w) = NaN;

    % Normalise PC coordinates to [0,1] for display
    % using the fixed crop limits so axes are stable across frames
    pc1_n = (pc1_c - ax_b_xlim(1)) / (ax_b_xlim(2) - ax_b_xlim(1));
    pc2_n = (pc2_c - ax_b_ylim(1)) / (ax_b_ylim(2) - ax_b_ylim(1));

    h_img = imagesc(ax_b, pc1_n, pc2_n, rho_n, [0 1]);
    set(ax_b, 'YDir', 'normal', 'Color', 'w');
    colormap(ax_b, density_cmap);
    set(h_img, 'AlphaData', double(mask_w));

    if max(rho_w(:)) > c
        % Rescale contour coordinates to [0,1] space
        [~, hc] = contour(ax_b, pc1_n, pc2_n, rho_w, [c c], '-', ...
                'LineColor', col_contour, 'LineWidth', 2.8);
    end

    xlim(ax_b, [0 1]);
    ylim(ax_b, [0 1]);

    xlabel(ax_b, 'PC1', 'FontSize', ftsz_label, 'FontWeight', 'bold');
    ylabel(ax_b, 'PC2', 'FontSize', ftsz_label, 'FontWeight', 'bold');
    % No title

    cb_b = colorbar(ax_b, 'Location', 'eastoutside');
    cb_b.Label.String      = 'Density';
    cb_b.Label.FontSize    = ftsz_label - 2;
    cb_b.Label.FontWeight  = 'bold';
    cb_b.Label.Interpreter = 'none';
    cb_b.FontSize          = ftsz_tick - 1;
    cb_b.Ticks             = [0 1];
    cb_b.TickLabels        = {'0','1'};

    set(ax_b, 'FontSize', ftsz_tick, 'FontWeight', 'bold', 'Box', 'on', ...
              'XColor', [0.1 0.1 0.1], 'YColor', [0.1 0.1 0.1], ...
              'LineWidth', 1.2, 'TickLength', [0.012 0.012], 'TickDir', 'out', ...
              'XTick', [0 1], 'XTickLabel', {'0','1'}, ...
              'YTick', [0 1], 'YTickLabel', {'0','1'});

    annotation(fig, 'textbox', [ax_right_x-0.04 ax_top_bot+ax_top_h-0.02 0.04 0.05], ...
        'String', 'B', 'FontSize', ftsz_panel, 'FontWeight', 'bold', ...
        'EdgeColor', 'none', 'Color', 'k');

    % ------------------------------------------------------------------
    % Panel C  (bottom, full width): normalised Reynolds decomposition
    % Both signals normalised to [0,1] independently.
    % y-axis ticks only at 0 and 1. Legend bottom-centre.
    % ------------------------------------------------------------------
    ax_c = axes(fig, 'Position', [ax_left_x ax_bot_bot 0.86 ax_bot_h]);
    hold(ax_c, 'on');

    % Ghost traces of full normalised signals (faint)
    h_g1 = plot(ax_c, t_int, s_interior_n, '-', 'Color', [col_interior 0.15], 'LineWidth', 0.9);
    h_g1.HandleVisibility = 'off';
    h_g2 = plot(ax_c, t_int, s_thresh_n,   '-', 'Color', [col_thresh   0.15], 'LineWidth', 0.9);
    h_g2.HandleVisibility = 'off';

    % Legend anchor handles
    h_int = plot(ax_c, NaN, NaN, '-', 'Color', col_interior, 'LineWidth', 3.0);
    h_thr = plot(ax_c, NaN, NaN, '-', 'Color', col_thresh,   'LineWidth', 3.0);

    if ki >= 2
        i_end  = min(ki, n_int);
        t_plot = t_int(1:i_end);

        h1 = plot(ax_c, t_plot, s_interior_n(1:i_end), '-', 'Color', col_interior, 'LineWidth', 3.0);
        h1.HandleVisibility = 'off';
        h2 = plot(ax_c, t_plot, s_thresh_n(1:i_end),   '-', 'Color', col_thresh,   'LineWidth', 3.0);
        h2.HandleVisibility = 'off';

        hl = xline(ax_c, t_now, '--', 'Color', [0.45 0.45 0.45], 'LineWidth', 1.4);
        hl.HandleVisibility = 'off';

        if ki <= n_int && isfinite(s_interior_n(ki))
            hd1 = plot(ax_c, t_int(ki), s_interior_n(ki), 'o', ...
                'MarkerSize', 9, 'MarkerFaceColor', col_interior, ...
                'MarkerEdgeColor', 'w', 'LineWidth', 1.5);
            hd1.HandleVisibility = 'off';
        end
        if ki <= n_int && isfinite(s_thresh_n(ki))
            hd2 = plot(ax_c, t_int(ki), s_thresh_n(ki), 'o', ...
                'MarkerSize', 9, 'MarkerFaceColor', col_thresh, ...
                'MarkerEdgeColor', 'w', 'LineWidth', 1.5);
            hd2.HandleVisibility = 'off';
        end
    end

    % Zero-reference line at 0 (not 0.5, since signals are independently normalised)
    hz = yline(ax_c, 0, '-', 'Color', col_zero, 'LineWidth', 1.0);
    hz.HandleVisibility = 'off';

    xlabel(ax_c, 'Time (s)',         'FontSize', ftsz_label, 'FontWeight', 'bold');
    ylabel(ax_c, 'ent. dens. rate', 'FontSize', ftsz_label, 'FontWeight', 'bold');

    % % In-axes label (no title to avoid overlap)
    % text(ax_c, t_win_sec(1) + diff([t_win_sec(1) t_win_sec(end)])*0.01, ...
    %            0.92, 'Reynolds decomposition', ...
    %      'FontSize', ftsz_title, 'FontWeight', 'bold', ...
    %      'VerticalAlignment', 'top', 'Interpreter', 'none', 'Color', 'k');

    % y-axis: [0 1] with ticks only at 0 and 1
    ylim(ax_c, [-0.08, 1.08]);
    xlim(ax_c, [t_win_sec(1), t_win_sec(end)]);

    set(ax_c, 'FontSize', ftsz_tick, 'FontWeight', 'bold', 'Box', 'on', ...
              'Color', 'w', 'XColor', [0.1 0.1 0.1], 'YColor', [0.1 0.1 0.1], ...
              'GridColor', [0.88 0.88 0.88], 'GridAlpha', 0.5, ...
              'LineWidth', 1.2, 'TickLength', [0.008 0.008], 'TickDir', 'out', ...
              'YTick', [0 1], 'YTickLabel', {'0','1'});
    grid(ax_c, 'on');

    % Legend at bottom centre of Panel C
    leg = legend(ax_c, [h_int, h_thr], ...
        {'int.', 'thresh.'}, ...
        'FontSize', ftsz_legend, 'Location', 'south', ...
        'Box', 'on', 'Color', 'w', 'EdgeColor', [0.75 0.75 0.75], ...
        'Orientation', 'horizontal');
    leg.ItemTokenSize = [22 8];

    annotation(fig, 'textbox', [ax_left_x-0.04 ax_bot_bot+ax_bot_h-0.01 0.04 0.05], ...
        'String', 'C', 'FontSize', ftsz_panel, 'FontWeight', 'bold', ...
        'EdgeColor', 'none', 'Color', 'k');

    % ------------------------------------------------------------------
    % Super-title: just frame number
    % ------------------------------------------------------------------
    annotation(fig, 'textbox', [0.04 0.962 0.92 0.034], ...
        'String', sprintf('Frame %d / %d', w, n_wins), ...
        'FontSize', ftsz_super, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'EdgeColor', 'none', 'BackgroundColor', 'none', ...
        'Color', 'k', 'Interpreter', 'none');

    drawnow;
    writeVideo(vw, getframe(fig));

    if mod(w, 20) == 0
        fprintf('  Frame %d/%d  (t=%.1fs)\n', w, n_wins, t_now);
    end
end

close(vw);
fprintf('\nMovie saved: %s\n', out_file);
fprintf('Done.\n');

% =========================================================================
% HELPER FUNCTIONS
% =========================================================================

function [rho, frac_outside] = estimate_density_2d(x1, x2, x1_edges, x2_edges, dv, smooth_sigma)
N_total      = length(x1);
in_grid      = x1 >= x1_edges(1) & x1 <= x1_edges(end) & ...
x2 >= x2_edges(1) & x2 <= x2_edges(end);
frac_outside = sum(~in_grid) / N_total;
counts = histcounts2(x2(in_grid), x1(in_grid), x2_edges, x1_edges);
if smooth_sigma > 0
counts = gaussian_smooth_2d(counts, smooth_sigma);
end
total = sum(counts(:)) * dv;
if total > 0
rho = counts / total;
else
rho = counts;
end
end

function out = gaussian_smooth_2d(img, sigma)
half_w = ceil(3*sigma);
kx     = -half_w:half_w;
kernel = exp(-0.5*(kx/sigma).^2);
kernel = kernel/sum(kernel);
out    = conv2(conv2(double(img), kernel, 'same'), kernel', 'same');
end

function cd_out = central_diff(f, dt)
cd_out = (f(3:end) - f(1:end-2)) / (2*dt);
end
