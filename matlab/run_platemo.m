function [X, F, C, HistoryX, HistoryF, HistoryFE, HistoryTime] = run_platemo(algorithmName, problemName, N, maxFE, M, D, platemoRoot, algorithmParameters, randomSeed)
%RUN_PLATEMO Generic bridge from Python to a PlatEMO algorithm/problem pair.

    if nargin < 9
        randomSeed = 1;
    end
    if nargin < 8
        algorithmParameters = [];
    end
    if nargin < 7
        platemoRoot = '';
    end

    if ~isempty(platemoRoot)
        if ~isfolder(platemoRoot)
            error('run_platemo:InvalidRoot', 'PlatEMO root does not exist: %s', platemoRoot);
        end
        addpath(genpath(platemoRoot));
    end
    bridgeDir = fileparts(mfilename('fullpath'));
    loggedProblemDir = fullfile(bridgeDir, 'logged_problems');
    if isfolder(loggedProblemDir)
        addpath(genpath(loggedProblemDir));
    end
    % Use the project RE definitions, including their evaluation logging.
    % Add them after PlatEMO so the optimizer remains PlatEMO's implementation.
    customProblemDir = fullfile(bridgeDir, 're_problems');
    if isfolder(customProblemDir)
        addpath(genpath(customProblemDir));
    end
    if isempty(which('platemo'))
        error('run_platemo:MissingPlatEMO', ...
              'platemo.m is not on the MATLAB path. Set --platemo-root or PLATEMO_ROOT.');
    end

    % PlatEMO resets MATLAB's random stream in platemo.m. Logged problem
    % classes restore this seed from their Setting method before initialization.
    global APS_RANDOM_SEED;
    APS_RANDOM_SEED = double(randomSeed);

    % Execute the algorithm class shipped by PlatEMO without a project-local
    % optimizer adapter. Evaluation logging is implemented by the problem.
    algorithmHandle = str2func(char(algorithmName));
    requestedProblem = upper(char(problemName));
    supportedProblems = {'DTLZ2', 'DTLZ7', 'RE21', 'RE31', 'RE32', 'RE34', 'RE35', 'RE37', 'RE41', 'RE61', 'RE91'};
    if ~ismember(requestedProblem, supportedProblems)
        error('run_platemo:UnsupportedProblem', 'Problem is outside the released benchmark: %s', requestedProblem);
    end
    if ismember(requestedProblem, {'DTLZ2', 'DTLZ7'})
        problemHandle = str2func(['Logged', requestedProblem]);
    else
        problemHandle = str2func(char(problemName));
    end
    if isempty(which(func2str(algorithmHandle)))
        error('run_platemo:UnknownAlgorithm', 'Unknown PlatEMO algorithm: %s', algorithmName);
    end
    if isempty(which(func2str(problemHandle)))
        error('run_platemo:UnknownProblem', 'Unknown PlatEMO problem: %s', problemName);
    end

    if isempty(algorithmParameters)
        algorithmSpec = algorithmHandle;
    else
        parameterCells = num2cell(double(algorithmParameters(:)'));
        algorithmSpec = [{algorithmHandle}, parameterCells];
    end

    global APS_EVAL_DECS APS_EVAL_OBJS APS_EVAL_CONS APS_EVAL_FE APS_EVAL_COUNT APS_EVAL_TIME APS_EVAL_START APS_EVAL_CAPACITY;
    % Native generational algorithms may complete their current offspring
    % batch after crossing maxFE, so reserve one additional population.
    APS_EVAL_CAPACITY = max(1, ceil(double(maxFE)) + ceil(double(N)));
    APS_EVAL_DECS = zeros(APS_EVAL_CAPACITY, double(D));
    APS_EVAL_OBJS = zeros(APS_EVAL_CAPACITY, double(M));
    APS_EVAL_CONS = zeros(APS_EVAL_CAPACITY, 0);
    APS_EVAL_FE = zeros(APS_EVAL_CAPACITY, 1);
    APS_EVAL_COUNT = 0;
    APS_EVAL_TIME = zeros(APS_EVAL_CAPACITY, 1);
    APS_EVAL_START = tic;

    [X, F, C] = platemo( ...
        'algorithm', algorithmSpec, ...
        'problem', problemHandle, ...
        'N', double(N), ...
        'maxFE', double(maxFE), ...
        'M', double(M), ...
        'D', double(D), ...
        'draw', false);
    used = 1:APS_EVAL_COUNT;
    HistoryX = APS_EVAL_DECS(used,:);
    HistoryF = APS_EVAL_OBJS(used,:);
    HistoryFE = APS_EVAL_FE(used,:);
    HistoryTime = APS_EVAL_TIME(used,:);
end
