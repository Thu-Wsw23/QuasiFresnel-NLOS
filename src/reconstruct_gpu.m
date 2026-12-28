function varargout = reconstruct_gpu(data, varargin)
% GPU entry point. The CPU and GPU share the same numerical implementation.
% Outputs stay on the device until gathered by the caller.
    if ~isa(data.meas,'gpuArray')
        data.meas = gpuArray(data.meas);
    end
    [varargout{1:nargout}] = reconstruct_from_cnlos_data(data, varargin{:});
end
