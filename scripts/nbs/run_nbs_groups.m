function run_nbs_groups(data_dir, groups_json, comparison, thresholds, directions, perms, out_dir, tmp_dir)
% Cut one two-group comparison out of the full stack and run NBS on it.
% Called by run_group_contrasts.sh.
%
%   data_dir     folder with similarities.mat, subjects.txt, design_matrix.txt
%   groups_json  clinical_groups.json or clinical_groups_strict.json
%   comparison   which entry of "comparisons" in the JSON, counting from 1
%   thresholds   t thresholds, e.g. [3.1 3.5]
%   directions   1, -1 or [1 -1]. 1 tests (first group > second) similarity.

nbs_home = fullfile(getenv('HOME'), 'tools', 'NBS1.2');
if ~exist(fullfile(nbs_home, 'NBSrun.m'), 'file')
    nbs_home = fullfile(getenv('HOME'), 'matlab', 'toolboxes', 'NBS1.2');
end
addpath(genpath(nbs_home));
maxNumCompThreads(16);   % shared machine: do not take every core

% 1. Who is in the comparison, as slice numbers of the full stack
json = jsondecode(fileread(groups_json));
pair = json.comparisons{comparison};
subjects = strsplit(strtrim(fileread(fullfile(data_dir, 'subjects.txt'))));
[found_a, a] = ismember(json.groups.(pair{1}), subjects);
[found_b, b] = ismember(json.groups.(pair{2}), subjects);
assert(all(found_a) && all(found_b), 'Some group members are not in the stack');
keep = [a(:); b(:)];     % this one list orders both the matrices and the design

% 2. Design: column 2 becomes 1 = first group, 0 = second group
X = readmatrix(fullfile(data_dir, 'design_matrix.txt'));
assert(size(X, 1) == numel(subjects), 'Design matrix and subject list differ');
X = X(keep, :);
X(:, 2) = [ones(numel(a), 1); zeros(numel(b), 1)];
X(:, all(X == 0, 1)) = [];   % a scanner nobody in this comparison used
assert(rank(X) == size(X, 2), 'Design matrix is rank deficient');

name = sprintf('%s_vs_%s', pair{1}, pair{2});
fprintf('%s: %d vs %d subjects, %d design columns\n', name, numel(a), numel(b), size(X, 2));

% 3. Temporary copies of just these slices
full_stack = load(fullfile(data_dir, 'similarities.mat'));
similarity_matrices = full_stack.similarity_matrices(:, :, keep);
clear full_stack
save(fullfile(tmp_dir, 'similarities.mat'), 'similarity_matrices', '-v7.3', '-nocompression');
clear similarity_matrices
writematrix(X, fullfile(tmp_dir, 'design_matrix.txt'), 'Delimiter', ' ');

% 4. NBS for every threshold and direction
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
% Bare file names: with a folder in the path, NBS first tries to read every file in it.
start_dir = cd(tmp_dir);
back = onCleanup(@() cd(start_dir));
for threshold = thresholds
    for direction = directions
        file = fullfile(out_dir, sprintf('%s_dir%+d_t%g_%dperms.mat', name, direction, threshold, perms));
        if exist(file, 'file')
            fprintf('Already done: %s\n', file);
            continue
        end
        result = run_once(direction, size(X, 2), threshold, perms);
        result.groups = pair;
        result.subjects = subjects(keep);
        result.design = X;
        save(file, 'result', '-v7.3');
        fprintf('Saved %s (%d significant component(s), %.2f h)\n', file, result.NBS.n, result.hours);
    end
end
end

function result = run_once(direction, columns, threshold, perms)
clear global nbs        % nothing left over from the previous run
global nbs
rng(1);                 % same shuffles if the run is repeated
contrast = zeros(1, columns);
contrast(2) = direction;
UI.method.ui = 'Run NBS';
UI.test.ui = 't-test';
UI.size.ui = 'Extent';
UI.thresh.ui = num2str(threshold);
UI.alpha.ui = '0.05';
UI.perms.ui = num2str(perms);
UI.contrast.ui = mat2str(contrast);
UI.design.ui = 'design_matrix.txt';
UI.matrices.ui = 'similarities.mat';
UI.exchange.ui = '';
UI.node_coor.ui = '';
UI.node_label.ui = '';
fprintf('%s | t = %g | contrast %s | %d permutations\n', datestr(now), threshold, UI.contrast.ui, perms);
timer = tic;
NBSrun(UI, []);
result.NBS = nbs.NBS;
result.UI = UI;
result.hours = toc(timer) / 3600;
end
