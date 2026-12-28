function varargout = reconstruct_from_cnlos_data(data, s, wiener, refine_ds)
    % reconstruct_from_cnlos_data Reconstruct albedo and depth from CNLOS data.
    %
    % Syntax:
    %   albedo = reconstruct_from_cnlos_data(data)
    %   [albedo, dep] = reconstruct_from_cnlos_data(data, s, wiener, refine_ds)
    %
    % Description:
    %   This function performs the reconstruction of albedo and optionally
    %   depth from a given CNLOS data structure. The input data should be in
    %   the form of a 'cnlos_data' structure which contains the wall_size,
    %   bin_resolution, a 3D matrix of measurements, and a flag for diffuse
    %   reflection. The function can take additional parameters to refine the
    %   reconstruction process.
    %
    % Inputs:
    %   data - A structure containing the following fields:
    %       wall_size      - The width of the measurement area.
    %       bin_resolution - The time resolution of the measurements.
    %       meas           - A 3D matrix (Nx x Ny x Nt) of measurements.
    %       is_diffuse     - A boolean flag indicating whether the data is
    %                        diffuse reflection.
    %
    %   s (optional) - A parameter used in the reconstruction. If not provided,
    %       it is chosen automatically.
    %
    %   wiener (optional) - Size of the kernel for Wiener filtering applied to
    %       the reconstructed albedo. If not provided, no Wiener filtering is
    %       applied.
    %
    %   refine_ds (optional) - A parameter used to refine the depth estimation.
    %       If provided, the depth is refined using s + refine_ds.
    %
    % Outputs:
    %   albedo - The reconstructed albedo image.
    %   dep (optional) - The reconstructed depth image.
    %
    % Example:
    %   % See main.m for construction of the data structure.
    %
    %   % Basic usage to get albedo
    %   albedo = reconstruct_from_cnlos_data(data);
    %
    %   % Full usage to get both albedo and depth
    %   [albedo, dep] = reconstruct_from_cnlos_data(data, [], 15, 5e-4);
    %
    % See also: wiener2

    % Extract data dimensions and constants
    [Nx, Ny, Nt] = size(data.meas);
    assert(ndims(data.meas)==3 && Nx==Ny && Nx>0 && isfloat(data.meas) && isreal(data.meas), ...
        'Expected real floating-point measurements of size N x N x Nt.');
    validateattributes(data.wall_size, {'numeric'}, {'scalar','real','finite','positive'});
    validateattributes(data.bin_resolution, {'numeric'}, {'scalar','real','finite','positive'});
    if nargin>=3 && ~isempty(wiener)
        validateattributes(wiener, {'numeric'}, {'scalar','integer','positive'});
    end
    if nargin>=4 && ~isempty(refine_ds)
        validateattributes(refine_ds, {'numeric'}, {'scalar','real','finite','positive'});
    end
    width = data.wall_size;
    c = 3e8; % light speed
    delta_r = c * data.bin_resolution / 2;

    % Calculate s if not provided
    if nargin < 2 || isempty(s)
        s1 = width / sqrt(4 * pi * Nx);
        s2 = 0.5 * sqrt(delta_r^2 * Nt / 0.1 / (2 * pi));
        s = max(s1, s2);
    end

    validateattributes(s, {'numeric'}, {'scalar','real','finite','positive'});
    sigma = (1 - 1i) * s;
    coords = linspace(-width, width, 2 * Nx);
    r = reshape((0:Nt-1) * delta_r, 1, 1, []);
    if isa(data.meas,'gpuArray')
        r = gpuArray(r);
        coords = gpuArray(coords);
    end
    if data.is_diffuse pow = 4; else pow = 2; end

    function blur_1d = get_blur_1d(sigma)
        blur_3d = sum(exp(-r.^2 / (2 * sigma^2)) .* r.^pow .* data.meas, 3);
        ker = exp(coords.^2 / (2 * sigma^2));
        blur_1d = conv2(ker, ker, blur_3d, 'same');
    end
    on_gpu = isa(data.meas,'gpuArray');
    if on_gpu
        device = gpuDevice;
        wait(device);
    end
    tic
    b1d = get_blur_1d(sigma);

    % Compute albedo
    albedo = abs(b1d);
    peak = max(albedo(:));
    if peak > 0, albedo = albedo / peak; end

    % Apply Wiener filter if wiener parameter is provided
    if nargin >= 3 && ~isempty(wiener)
        if peak > 0
            albedo = wiener2(albedo, [wiener, wiener]);
        end
        albedo(~isfinite(albedo)) = 0;
    end

    varargout{1} = albedo;
    % Check if we need to compute dep
    if nargout > 1
        dsigma = 1e-7 * (1 - 1i);
        diff = (get_blur_1d(sigma + dsigma) - b1d) / dsigma;
        dep2 = abs(sigma^3 * diff ./ b1d);

        if nargin < 4 || isempty(refine_ds)
            dep = sqrt(dep2);
        else
            sigma1 = sigma + refine_ds * (1 - 1i);
            domega = real(1j / (2 * sigma1^2) - 1j / (2 * sigma^2));
            angle_old = domega * dep2;

            arg = angle(get_blur_1d(sigma1) ./ b1d);
            angle_new = arg + 2 * pi * round((angle_old - arg) / (2 * pi));
            dep = sqrt(max(angle_new, 0) / domega);
        end

        dep(~isfinite(dep)) = 0;
        varargout{2} = dep;
    end
    if on_gpu, wait(device); end
    toc
end
