function [b3d,width] = create_blur3d_interactive(s, max_range)
% Integrate unaligned dynamic measurements. max_range is in metres.
    folder = fullfile(fileparts(fileparts(mfilename('fullpath'))),'data');
    f = fullfile(folder,'meas_32.mat');
    g = fullfile(folder,'tof_32.mat');
    assert(isfile(f) && isfile(g), ...
        'Optional dynamic data required: data/meas_32.mat and data/tof_32.mat.');
    load(f,'meas');
    load(g,'tofgrid');
    width = 2;
    dr = 0.0096 / 2;
    [~,nx,ny,nt] = size(meas);
    tof = reshape(dr/32*tofgrid,1,nx,ny,1);
    r = reshape(dr.*(0:nt-1),1,1,1,nt) - tof;
    sigma = (1-1i)*s;
    weights = r.^2 .* exp(-r.^2/(2*sigma^2));
    weights(r<0 | r>max_range) = 0;
    b3d = sum(meas .* weights,4) .* dr;
end
