function log_platemo_evaluations(Population)
%LOG_PLATEMO_EVALUATIONS Record one true PlatEMO evaluation batch in place.
    global APS_EVAL_DECS APS_EVAL_OBJS APS_EVAL_CONS APS_EVAL_FE APS_EVAL_COUNT APS_EVAL_TIME APS_EVAL_START APS_EVAL_CAPACITY;
    if isempty(APS_EVAL_COUNT)
        APS_EVAL_COUNT = 0;
    end
    n = length(Population);
    if n == 0
        return;
    end

    first = APS_EVAL_COUNT + 1;
    last = APS_EVAL_COUNT + n;
    if isempty(APS_EVAL_CAPACITY)
        APS_EVAL_CAPACITY = size(APS_EVAL_DECS,1);
    end
    if last > APS_EVAL_CAPACITY
        newCapacity = max(last, max(1, 2*APS_EVAL_CAPACITY));
        APS_EVAL_DECS(newCapacity,size(APS_EVAL_DECS,2)) = 0;
        APS_EVAL_OBJS(newCapacity,size(APS_EVAL_OBJS,2)) = 0;
        APS_EVAL_FE(newCapacity,1) = 0;
        APS_EVAL_TIME(newCapacity,1) = 0;
        if size(APS_EVAL_CONS,2) > 0
            APS_EVAL_CONS(newCapacity,size(APS_EVAL_CONS,2)) = 0;
        end
        APS_EVAL_CAPACITY = newCapacity;
    end

    decs = Population.decs;
    objs = Population.objs;
    cons = Population.cons;
    if APS_EVAL_COUNT == 0 && size(APS_EVAL_CONS,2) ~= size(cons,2)
        APS_EVAL_CONS = zeros(APS_EVAL_CAPACITY,size(cons,2));
    elseif size(APS_EVAL_CONS,2) ~= size(cons,2)
        error('log_platemo_evaluations:ConstraintWidthChanged', ...
              'The number of constraint columns changed during one run.');
    end

    APS_EVAL_DECS(first:last,:) = decs;
    APS_EVAL_OBJS(first:last,:) = objs;
    APS_EVAL_CONS(first:last,:) = cons;
    APS_EVAL_FE(first:last,1) = (first:last)';
    APS_EVAL_TIME(first:last,1) = toc(APS_EVAL_START);
    APS_EVAL_COUNT = last;
end
