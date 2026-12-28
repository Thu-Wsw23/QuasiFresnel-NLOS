% Quasi-Fresnel reconstruction of the 512 x 512 Kylin (Netsuke) scene.
data_name = 'netsuke512';
wall_size = 0.6;             % metres
bin_resolution = 0.002 / 3e8; % seconds
tmax = 500;
is_diffuse = true;
s = 0.01;
wiener = [];                 % 11 for the refined albedo
refine_ds = [];              % 5e-4 for refined depth
compute_depth = false;
use_gpu = false;

root = fileparts(fileparts(mfilename('fullpath')));
filename = fullfile(root, 'data', [data_name '.mat']);
assert(isfile(filename), 'Missing measurement file: %s', filename);
input_data = load(filename, 'meas');
assert(isfield(input_data,'meas') && ndims(input_data.meas)==3, ...
    'Expected a 3-D variable named meas.');
validateattributes(tmax, {'numeric'}, {'scalar','integer','positive','<=',size(input_data.meas,3)});
data = struct('wall_size', wall_size, 'bin_resolution', bin_resolution, ...
    'meas', input_data.meas(:,:,1:tmax), 'is_diffuse', is_diffuse);
clear input_data
solver = @reconstruct_from_cnlos_data;
if use_gpu
    assert(exist('gpuDeviceCount','file') && gpuDeviceCount > 0, ...
        'GPU unavailable. Set use_gpu to false.');
    data.meas = gpuArray(data.meas);
    solver = @reconstruct_gpu;
end
depth = [];

if compute_depth
    [albedo, depth] = solver(data, s, wiener, refine_ds);
else
    albedo = solver(data, s, wiener);
end
if use_gpu
    albedo = gather(albedo);
    if compute_depth, depth = gather(depth); end
end

figure('Name', data_name);
subplot(1,1+compute_depth,1);
imagesc(albedo); axis image off; colormap(gca,gray); title('Albedo');
if compute_depth
    subplot(1,2,2);
    imagesc(depth); axis image off; colorbar; title('Depth (m)');
end
