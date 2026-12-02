Ts_1ms     = 0.001;
Ts_2ms     = 0.002;
FPS_MuJoCo = 60;

P_G1D_CONFIG = struct();
P_G1D_CONFIG.Ts_1ms     = Ts_1ms;
P_G1D_CONFIG.Ts_2ms     = Ts_2ms;
P_G1D_CONFIG.FPS_MuJoCo = FPS_MuJoCo;
P_G1D_CONFIG.wheel_radius_m = 0.0848;
P_G1D_CONFIG.wheel_track_m  = 0.4062;
P_G1D_CONFIG.nu             = 24;
P_G1D_CONFIG.home_q = [ ...
    0.0; 0.0; ...
    0.05; 0.05; ...
    0.05; 0.0; ...
    0.25; 0.22; 0.0; 0.90; 0.0; 0.0; 0.0; ...
    0.25; -0.22; 0.0; 0.90; 0.0; 0.0; 0.0; ...
    0.041; 0.041; 0.041; 0.041];

assignin('base', 'Ts_1ms', Ts_1ms);
assignin('base', 'Ts_2ms', Ts_2ms);
assignin('base', 'FPS_MuJoCo', FPS_MuJoCo);
assignin('base', 'P_G1D_CONFIG', P_G1D_CONFIG);
