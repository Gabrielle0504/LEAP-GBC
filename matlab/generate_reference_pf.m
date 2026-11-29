function ReferencePF = generate_reference_pf(problemName,M,D,sampleCount,platemoRoot)
%GENERATE_REFERENCE_PF Return PlatEMO's full-dimensional true PF sample.
% Generated references are used only for offline full-dimensional reporting.

    if nargin < 5
        platemoRoot = '';
    end
    if ~isempty(platemoRoot)
        if ~isfolder(platemoRoot)
            error('generate_reference_pf:InvalidRoot', ...
                  'PlatEMO root does not exist: %s', platemoRoot);
        end
        addpath(genpath(platemoRoot));
    end
    % PlatEMO class files use upper-case benchmark names.  This matters on
    % Linux even though MATLAB on Windows accepts the lower-case CLI names.
    requestedProblem = upper(char(problemName));
    if ~ismember(requestedProblem, {'DTLZ2', 'DTLZ7'})
        error('generate_reference_pf:UnsupportedProblem', 'Only DTLZ2 and DTLZ7 are part of this release.');
    end

    rng(1,'twister');
    Problem = feval(requestedProblem,'M',double(M),'D',double(D));
    ReferencePF = double(Problem.GetOptimum(double(sampleCount)));
    ReferencePF = ReferencePF(all(isfinite(ReferencePF),2),:);
    ReferencePF = unique(ReferencePF,'rows','stable');
end
