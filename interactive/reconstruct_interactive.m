% Optional unaligned dynamic data demo. Close the figure to stop playback.
s = 0.15;
max_range = 3.12; % metres
[b3d,width] = create_blur3d_interactive(s,max_range);
[nframes,nx,~] = size(b3d);
sigma = (1-1i)*s;
ker = exp(linspace(-width,width,2*nx).^2/(2*sigma^2));
fig = figure('Name','Dynamic NLOS');
im = imagesc(zeros(nx),[0 1]);
axis image off; colormap gray;
for frame = 1:nframes
    if ~isgraphics(fig), break; end
    albedo = abs(conv2(ker,ker,squeeze(b3d(frame,:,:)),'same'));
    peak = max(albedo(:));
    if peak > 0, albedo = albedo / peak; end
    set(im,'CData',albedo);
    drawnow;
    pause(0.25);
end
