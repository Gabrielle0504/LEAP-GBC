function reset_platemo_random_seed()
%RESET_PLATEMO_RANDOM_SEED Restore the run seed after PlatEMO initialization.
    global APS_RANDOM_SEED;
    if ~isempty(APS_RANDOM_SEED)
        rng(double(APS_RANDOM_SEED), 'twister');
    end
end
