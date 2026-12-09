function run_nbs(data_dir, direction, perms)
% Run NBS on one folder made by prepare_nbs_inputs.py, for one contrast.
%
%   run_nbs('sim_500', 1, 500)    tests Unhealthy > Healthy similarity
%   run_nbs('sim_500', -1, 500)   tests Healthy > Unhealthy similarity
%
% The result is saved in <data_dir>/result_<direction>_<perms>perms.mat

nbs_home = fullfile(getenv('HOME'), 'tools', 'NBS1.2');
if ~exist(fullfile(nbs_home, 'NBSrun.m'), 'file')
    nbs_home = fullfile(getenv('HOME'), 'matlab', 'toolboxes', 'NBS1.2');
end
addpath(genpath(nbs_home));
maxNumCompThreads(16);   % shared machine: do not take every core
rng(1);                  % same shuffles if the run is repeated

% Work inside the folder and use bare file names. With a folder in the path,
% NBS first tries to read every file in that folder as a matrix.
start_dir = cd(data_dir);
back = onCleanup(@() cd(start_dir));

contrast = [0 direction 0 0 0 0 0 0];   % column 2 is "unhealthy"
UI.method.ui = 'Run NBS';
UI.test.ui = 't-test';
UI.size.ui = 'Extent';
UI.thresh.ui = '3.1';
UI.alpha.ui = '0.05';
UI.perms.ui = num2str(perms);
UI.contrast.ui = mat2str(contrast);
UI.design.ui = 'design_matrix.txt';
UI.matrices.ui = 'similarities.mat';
UI.exchange.ui = '';
UI.node_coor.ui = '';
UI.node_label.ui = '';

fprintf('%s | %s | contrast %s | %d permutations\n', datestr(now), pwd, UI.contrast.ui, perms);
timer = tic;
global nbs
NBSrun(UI, []);
hours = toc(timer) / 3600;

% Save the results only: nbs.GLM.y is a second copy of all the data.
result.NBS = nbs.NBS;
result.UI = UI;
result.hours = hours;
name = sprintf('result_%+d_%dperms.mat', direction, perms);
save(name, 'result', '-v7.3');
fprintf('Finished in %.2f h: %d significant component(s)\n', hours, nbs.NBS.n);
disp(nbs.NBS.pval);
end
