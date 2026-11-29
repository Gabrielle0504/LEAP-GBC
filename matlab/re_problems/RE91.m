classdef RE91 < REProblemBase
    % Nominal RE91 uses the inherited FE logger and fixed disturbance means.
    methods
        function Setting(obj)
            obj.M = 9;
            obj.D = 7;
            obj.lower = [0.5 0.45 0.5 0.5 0.875 0.4 0.4];
            obj.upper = [1.5 1.35 1.5 1.5 2.625 1.2 1.2];
            obj.encoding = ones(1, obj.D);
            reset_platemo_random_seed();
        end

        function PopObj = CalObj(~, PopDec)
            PopObj = re91_nominal_objectives(double(PopDec));
        end
    end
end
