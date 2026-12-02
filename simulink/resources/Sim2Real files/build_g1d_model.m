function build_g1d_model()
here = fileparts(mfilename('fullpath'));
resourcesFolder = fileparts(here);
xmlPath = fullfile(resourcesFolder, 'MuJoCo files', 'unitree_G1_D.xml');
mdlName = 'Sim2Real_Unitree_G1D';
mdlPath = fullfile(here, [mdlName '.slx']);

if bdIsLoaded(mdlName)
    close_system(mdlName, 0);
end

oldDir = pwd;
cleanupObj = onCleanup(@() cd(oldDir));
cd(fullfile(resourcesFolder, 'MuJoCo files'));

addpath(here, '-begin');
addpath(fullfile(resourcesFolder, 'MuJoCo files'), '-begin');

run(fullfile(here, 'sim2real_g1d_config.m'));
[ctrlBusName, sensBusName, ~, ~, ~] = mj_initbus(xmlPath); %#ok<ASGLU>

RUN_MODE = Simulink.Parameter(0);
RUN_MODE.CoderInfo.StorageClass = 'SimulinkGlobal';
assignin('base', 'RUN_MODE', RUN_MODE);

new_system(mdlName);
load_system('simulink');
load_system('mjLib');
load_system('ros2lib');

set_param(mdlName, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', 'Ts_1ms', ...
    'StopTime', '5.0', ...
    'InitFcn', 'launcher_g1d');

rt = sfroot;

% Top-level supervisor
add_block('simulink/Sources/Digital Clock', [mdlName '/Clock'], ...
    'SampleTime', 'Ts_2ms', 'Position', [40 130 95 160]);

add_block('simulink/User-Defined Functions/MATLAB Function', [mdlName '/G1D_SUPERVISOR'], ...
    'Position', [160 80 340 220]);
chSup = rt.find('-isa', 'Stateflow.EMChart', 'Path', [mdlName '/G1D_SUPERVISOR']);
chSup.Script = strjoin({
    'function [u_cmd, twist_v, twist_w, q_ref_body] = g1d_supervisor(t)'
    '%#codegen'
    'u_cmd = zeros(24, 1);'
    'u_cmd(3:4) = [0.05; 0.05];'
    'u_cmd(5:6) = [0.05; 0.0];'
    'u_cmd(7:13)  = [0.25;  0.22; 0.0; 0.90; 0.0; 0.0; 0.0];'
    'u_cmd(14:20) = [0.25; -0.22; 0.0; 0.90; 0.0; 0.0; 0.0];'
    'twist_v = 0.0;'
    'twist_w = 0.0;'
    'if t >= 1.0 && t < 3.5'
    '    u_cmd(1) = -3.0;'
    '    u_cmd(2) =  3.0;'
    '    twist_v = 3.0 * 0.0848;'
    '    alpha = min(1.0, (t - 1.0) / 2.0);'
    '    lift = 0.05 + 0.12 * alpha;'
    '    u_cmd(3:4) = [lift; lift];'
    '    u_cmd(7)  = 0.25 - 0.55 * alpha;'
    '    u_cmd(14) = 0.25 - 0.55 * alpha;'
    '    grip = 0.041 - 0.036 * alpha;'
    '    u_cmd(21:24) = grip;'
    'elseif t >= 3.5'
    '    u_cmd(3:4) = [0.17; 0.17];'
    '    u_cmd(7)  = -0.30;'
    '    u_cmd(14) = -0.30;'
    '    u_cmd(21:24) = 0.005;'
    'else'
    '    u_cmd(21:24) = 0.041;'
    'end'
    'q_ref_body = u_cmd(3:24);'
    'end'
}, newline);

% Variant Subsystem
varSub = [mdlName '/SIM2REAL_BACKEND'];
add_block('simulink/Ports & Subsystems/Variant Subsystem', varSub, ...
    'Position', [430 70 650 250], ...
    'VariantControlMode', 'expression');

% Remove default Variant1/Variant2 if present and configure custom variants
subBlks = find_system(varSub, 'MatchFilter', @Simulink.match.allVariants, 'SearchDepth', 1, 'BlockType', 'SubSystem');
for k = 1:numel(subBlks)
    if ~strcmp(subBlks{k}, varSub)
        delete_block(subBlks{k});
    end
end
linesInVar = find_system(varSub, 'MatchFilter', @Simulink.match.allVariants, 'FindAll', 'on', 'SearchDepth', 1, 'Type', 'line');
delete_line(linesInVar);
portsInVar = find_system(varSub, 'MatchFilter', @Simulink.match.allVariants, 'SearchDepth', 1, 'BlockType', 'Inport');
for k = 1:numel(portsInVar), delete_block(portsInVar{k}); end
portsOutVar = find_system(varSub, 'MatchFilter', @Simulink.match.allVariants, 'SearchDepth', 1, 'BlockType', 'Outport');
for k = 1:numel(portsOutVar), delete_block(portsOutVar{k}); end

% Recreate clean Variant ports
add_block('simulink/Sources/In1',  [varSub '/u_cmd'],      'Port', '1', 'Position', [30 40 60 54]);
add_block('simulink/Sources/In1',  [varSub '/twist_v'],    'Port', '2', 'Position', [30 100 60 114]);
add_block('simulink/Sources/In1',  [varSub '/twist_w'],    'Port', '3', 'Position', [30 160 60 174]);
add_block('simulink/Sources/In1',  [varSub '/q_ref_body'], 'Port', '4', 'Position', [30 220 60 234]);
add_block('simulink/Sinks/Out1',   [varSub '/q_meas'],     'Port', '1', 'Position', [520 40 550 54]);
add_block('simulink/Sinks/Out1',   [varSub '/dq_meas'],    'Port', '2', 'Position', [520 100 550 114]);
add_block('simulink/Sinks/Out1',   [varSub '/tau_meas'],   'Port', '3', 'Position', [520 160 550 174]);
add_block('simulink/Sinks/Out1',   [varSub '/imu_quat'],   'Port', '4', 'Position', [520 220 550 234]);

%% Backend 1: MuJoCo G1-D (RUN_MODE == 0)
mjSub = [varSub '/MuJoCo_G1D'];
add_block('simulink/Ports & Subsystems/Subsystem', mjSub, ...
    'Position', [180 30 390 150], ...
    'VariantControl', 'RUN_MODE == 0');
cleanSub(mjSub);

add_block('simulink/Sources/In1',  [mjSub '/u_cmd'],      'Port', '1', 'Position', [30 60 60 74]);
add_block('simulink/Sources/In1',  [mjSub '/twist_v'],    'Port', '2', 'Position', [30 120 60 134]);
add_block('simulink/Sources/In1',  [mjSub '/twist_w'],    'Port', '3', 'Position', [30 160 60 174]);
add_block('simulink/Sources/In1',  [mjSub '/q_ref_body'], 'Port', '4', 'Position', [30 200 60 214]);
add_block('simulink/Sinks/Terminator', [mjSub '/Term_v'], 'Position', [90 120 110 134]);
add_block('simulink/Sinks/Terminator', [mjSub '/Term_w'], 'Position', [90 160 110 174]);
add_block('simulink/Sinks/Terminator', [mjSub '/Term_q'], 'Position', [90 200 110 214]);
add_line(mjSub, 'twist_v/1', 'Term_v/1');
add_line(mjSub, 'twist_w/1', 'Term_w/1');
add_line(mjSub, 'q_ref_body/1', 'Term_q/1');

add_block('mjLib/MuJoCo Plant', [mjSub '/MuJoCo_G1D_Plant'], ...
    'Position', [150 40 310 110], ...
    'xmlFileRel', 'unitree_G1_D.xml', ...
    'xmlFile', 'unitree_G1_D.xml', ...
    'controlInterfaceType', 'Vector', ...
    'depthOutOption', 'off', ...
    'visualFPS', '60');

add_block('simulink/Signal Attributes/Rate Transition', [mjSub '/RT_cmd'], ...
    'Position', [90 52 125 82]);
add_block('simulink/User-Defined Functions/MATLAB Function', [mjSub '/UNPACK_MJ_SENSORS'], ...
    'Position', [360 35 500 135]);
chUnpackMj = rt.find('-isa', 'Stateflow.EMChart', 'Path', [mjSub '/UNPACK_MJ_SENSORS']);
chUnpackMj.Script = strjoin({
    'function [q_meas, dq_meas, tau_meas, imu_quat] = unpack_mj_sensors(s)'
    '%#codegen'
    'q_meas = ['
    '    double(s.Left_Wheel_Joint_pos); double(s.Right_Wheel_Joint_pos);'
    '    double(s.LZ_mt_Joint_pos); double(s.LZ_it_Joint_pos);'
    '    double(s.Yaw_Joint_pos); double(s.torso_Joint_pos);'
    '    double(s.left_shoulder_pitch_joint_pos); double(s.left_shoulder_roll_joint_pos); double(s.left_shoulder_yaw_joint_pos);'
    '    double(s.left_elbow_joint_pos); double(s.left_wrist_roll_joint_pos); double(s.left_wrist_pitch_joint_pos); double(s.left_wrist_yaw_joint_pos);'
    '    double(s.right_shoulder_pitch_joint_pos); double(s.right_shoulder_roll_joint_pos); double(s.right_shoulder_yaw_joint_pos);'
    '    double(s.right_elbow_joint_pos); double(s.right_wrist_roll_joint_pos); double(s.right_wrist_pitch_joint_pos); double(s.right_wrist_yaw_joint_pos);'
    '    double(s.left_dex1_finger_joint_1_pos); double(s.left_dex1_finger_joint_2_pos);'
    '    double(s.right_dex1_finger_joint_1_pos); double(s.right_dex1_finger_joint_2_pos)];'
    'dq_meas = ['
    '    double(s.Left_Wheel_Joint_vel); double(s.Right_Wheel_Joint_vel);'
    '    double(s.LZ_mt_Joint_vel); double(s.LZ_it_Joint_vel);'
    '    double(s.Yaw_Joint_vel); double(s.torso_Joint_vel);'
    '    double(s.left_shoulder_pitch_joint_vel); double(s.left_shoulder_roll_joint_vel); double(s.left_shoulder_yaw_joint_vel);'
    '    double(s.left_elbow_joint_vel); double(s.left_wrist_roll_joint_vel); double(s.left_wrist_pitch_joint_vel); double(s.left_wrist_yaw_joint_vel);'
    '    double(s.right_shoulder_pitch_joint_vel); double(s.right_shoulder_roll_joint_vel); double(s.right_shoulder_yaw_joint_vel);'
    '    double(s.right_elbow_joint_vel); double(s.right_wrist_roll_joint_vel); double(s.right_wrist_pitch_joint_vel); double(s.right_wrist_yaw_joint_vel);'
    '    double(s.left_dex1_finger_joint_1_vel); double(s.left_dex1_finger_joint_2_vel);'
    '    double(s.right_dex1_finger_joint_1_vel); double(s.right_dex1_finger_joint_2_vel)];'
    'tau_meas = ['
    '    double(s.Left_Wheel_vel_frc); double(s.Right_Wheel_vel_frc);'
    '    double(s.LZ_mt_pos_frc); double(s.LZ_it_pos_frc);'
    '    double(s.Yaw_pos_frc); double(s.torso_pos_frc);'
    '    double(s.left_shoulder_pitch_joint_pos_frc); double(s.left_shoulder_roll_joint_pos_frc); double(s.left_shoulder_yaw_joint_pos_frc);'
    '    double(s.left_elbow_joint_pos_frc); double(s.left_wrist_roll_joint_pos_frc); double(s.left_wrist_pitch_joint_pos_frc); double(s.left_wrist_yaw_joint_pos_frc);'
    '    double(s.right_shoulder_pitch_joint_pos_frc); double(s.right_shoulder_roll_joint_pos_frc); double(s.right_shoulder_yaw_joint_pos_frc);'
    '    double(s.right_elbow_joint_pos_frc); double(s.right_wrist_roll_joint_pos_frc); double(s.right_wrist_pitch_joint_pos_frc); double(s.right_wrist_yaw_joint_pos_frc);'
    '    double(s.left_dex1_finger_1_pos_frc); double(s.left_dex1_finger_2_pos_frc);'
    '    double(s.right_dex1_finger_1_pos_frc); double(s.right_dex1_finger_2_pos_frc)];'
    'imu_quat = double(s.imu_quat(:));'
    'end'
}, newline);
sArg = chUnpackMj.find('-isa', 'Stateflow.Data', 'Name', 's');
sArg.DataType = ['Bus: ' sensBusName];

add_block('simulink/Sinks/Out1', [mjSub '/q_meas'],   'Port', '1', 'Position', [560 40 590 54]);
add_block('simulink/Sinks/Out1', [mjSub '/dq_meas'],  'Port', '2', 'Position', [560 70 590 84]);
add_block('simulink/Sinks/Out1', [mjSub '/tau_meas'], 'Port', '3', 'Position', [560 100 590 114]);
add_block('simulink/Sinks/Out1', [mjSub '/imu_quat'], 'Port', '4', 'Position', [560 130 590 144]);

add_line(mjSub, 'u_cmd/1', 'RT_cmd/1');
add_line(mjSub, 'RT_cmd/1', 'MuJoCo_G1D_Plant/1');
add_line(mjSub, 'MuJoCo_G1D_Plant/1', 'UNPACK_MJ_SENSORS/1');
add_line(mjSub, 'UNPACK_MJ_SENSORS/1', 'q_meas/1');
add_line(mjSub, 'UNPACK_MJ_SENSORS/2', 'dq_meas/1');
add_line(mjSub, 'UNPACK_MJ_SENSORS/3', 'tau_meas/1');
add_line(mjSub, 'UNPACK_MJ_SENSORS/4', 'imu_quat/1');

%% Backend 2: ROS 2 G1-D (RUN_MODE == 1)
rosSub = [varSub '/ROS2_G1D'];
add_block('simulink/Ports & Subsystems/Subsystem', rosSub, ...
    'Position', [180 180 390 300], ...
    'VariantControl', 'RUN_MODE == 1');
cleanSub(rosSub);

add_block('simulink/Sources/In1',  [rosSub '/u_cmd'],      'Port', '1', 'Position', [30 20 60 34]);
add_block('simulink/Sources/In1',  [rosSub '/twist_v'],    'Port', '2', 'Position', [30 70 60 84]);
add_block('simulink/Sources/In1',  [rosSub '/twist_w'],    'Port', '3', 'Position', [30 110 60 124]);
add_block('simulink/Sources/In1',  [rosSub '/q_ref_body'], 'Port', '4', 'Position', [30 180 60 194]);
add_block('simulink/Sinks/Terminator', [rosSub '/Term_u'], 'Position', [90 20 110 34]);
add_line(rosSub, 'u_cmd/1', 'Term_u/1');

% Twist /cmd_vel publisher
add_block('ros2lib/Blank Message', [rosSub '/Blank_Twist'], ...
    'entityType', 'geometry_msgs/Twist', 'messageType', 'geometry_msgs/Twist', 'Position', [140 50 220 90]);
add_block('simulink/Signal Routing/Bus Assignment', [rosSub '/Assign_Twist'], ...
    'AssignedSignals', 'linear.x,angular.z', 'Position', [270 50 350 125]);
add_block('ros2lib/Publish', [rosSub '/Pub_CmdVel'], ...
    'topicSource', 'Specify your own', 'topic', '/cmd_vel', 'messageType', 'geometry_msgs/Twist', 'Position', [400 70 490 110]);
add_line(rosSub, 'Blank_Twist/1', 'Assign_Twist/1');
add_line(rosSub, 'twist_v/1', 'Assign_Twist/2');
add_line(rosSub, 'twist_w/1', 'Assign_Twist/3');
add_line(rosSub, 'Assign_Twist/1', 'Pub_CmdVel/1');

% unitree_hg/LowCmd publisher for body/lift/arms/Dex1
add_block('ros2lib/Blank Message', [rosSub '/Blank_LowCmd'], ...
    'entityType', 'unitree_hg/LowCmd', 'messageType', 'unitree_hg/LowCmd', 'Position', [140 150 220 190]);
add_block('simulink/User-Defined Functions/MATLAB Function', [rosSub '/PACK_LOWCMD'], ...
    'Position', [265 150 375 215]);
chPackRos = rt.find('-isa', 'Stateflow.EMChart', 'Path', [rosSub '/PACK_LOWCMD']);
chPackRos.Script = strjoin({
    'function cmd_out = pack_lowcmd_g1d(cmd_blank, q_ref_body)'
    '%#codegen'
    'cmd_out = cmd_blank;'
    'cmd_out.mode_pr = uint8(0);'
    'cmd_out.mode_machine = uint8(1);'
    'n = min(int32(22), int32(numel(q_ref_body)));'
    'for i = 1:n'
    '    cmd_out.motor_cmd(i).mode = uint8(1);'
    '    cmd_out.motor_cmd(i).q = single(q_ref_body(i));'
    '    cmd_out.motor_cmd(i).kp = single(40.0);'
    '    cmd_out.motor_cmd(i).kd = single(2.0);'
    'end'
    'end'
}, newline);
lowCmdBus = ros.slros2.internal.bus.Util.createBusIfNeeded('unitree_hg/LowCmd', mdlName);
cmdArg = chPackRos.find('-isa', 'Stateflow.Data', 'Name', 'cmd_blank');
cmdArg.DataType = ['Bus: ' lowCmdBus];
cmdOutArg = chPackRos.find('-isa', 'Stateflow.Data', 'Name', 'cmd_out');
cmdOutArg.DataType = ['Bus: ' lowCmdBus];

add_block('ros2lib/Publish', [rosSub '/Pub_LowCmd'], ...
    'topicSource', 'Specify your own', 'topic', '/lowcmd', 'messageType', 'unitree_hg/LowCmd', 'Position', [410 165 495 205]);
add_line(rosSub, 'Blank_LowCmd/1', 'PACK_LOWCMD/1');
add_line(rosSub, 'q_ref_body/1', 'PACK_LOWCMD/2');
add_line(rosSub, 'PACK_LOWCMD/1', 'Pub_LowCmd/1');

% unitree_hg/LowState subscriber
add_block('ros2lib/Subscribe', [rosSub '/Sub_LowState'], ...
    'topicSource', 'Specify your own', 'topic', '/lowstate', 'messageType', 'unitree_hg/LowState', 'sampleTime', 'Ts_2ms', ...
    'Position', [140 250 230 300]);
add_block('simulink/Sinks/Terminator', [rosSub '/Term_IsNew'], 'Position', [255 245 275 265]);
add_block('simulink/User-Defined Functions/MATLAB Function', [rosSub '/UNPACK_LOWSTATE'], ...
    'Position', [290 250 420 340]);
chUnpackRos = rt.find('-isa', 'Stateflow.EMChart', 'Path', [rosSub '/UNPACK_LOWSTATE']);
chUnpackRos.Script = strjoin({
    'function [q_meas, dq_meas, tau_meas, imu_quat] = unpack_lowstate_g1d(msg_in)'
    '%#codegen'
    'q_meas   = zeros(24, 1);'
    'dq_meas  = zeros(24, 1);'
    'tau_meas = zeros(24, 1);'
    'for i = 1:22'
    '    q_meas(i + 2)   = double(msg_in.motor_state(i).q);'
    '    dq_meas(i + 2)  = double(msg_in.motor_state(i).dq);'
    '    tau_meas(i + 2) = double(msg_in.motor_state(i).tau_est);'
    'end'
    'imu_quat = double(msg_in.imu_state.quaternion(:));'
    'end'
}, newline);
lowStateBus = ros.slros2.internal.bus.Util.createBusIfNeeded('unitree_hg/LowState', mdlName);
msgArg = chUnpackRos.find('-isa', 'Stateflow.Data', 'Name', 'msg_in');
msgArg.DataType = ['Bus: ' lowStateBus];

add_line(rosSub, 'Sub_LowState/1', 'Term_IsNew/1');
add_line(rosSub, 'Sub_LowState/2', 'UNPACK_LOWSTATE/1');

add_block('simulink/Sinks/Out1', [rosSub '/q_meas'],   'Port', '1', 'Position', [520 245 550 259]);
add_block('simulink/Sinks/Out1', [rosSub '/dq_meas'],  'Port', '2', 'Position', [520 275 550 289]);
add_block('simulink/Sinks/Out1', [rosSub '/tau_meas'], 'Port', '3', 'Position', [520 305 550 319]);
add_block('simulink/Sinks/Out1', [rosSub '/imu_quat'], 'Port', '4', 'Position', [520 335 550 349]);
add_line(rosSub, 'UNPACK_LOWSTATE/1', 'q_meas/1');
add_line(rosSub, 'UNPACK_LOWSTATE/2', 'dq_meas/1');
add_line(rosSub, 'UNPACK_LOWSTATE/3', 'tau_meas/1');
add_line(rosSub, 'UNPACK_LOWSTATE/4', 'imu_quat/1');

% Variant Subsystem automatically routes matching Inport/Outport indices across variants

% Top-level wiring + Workspace logging
add_line(mdlName, 'Clock/1', 'G1D_SUPERVISOR/1');
add_line(mdlName, 'G1D_SUPERVISOR/1', 'SIM2REAL_BACKEND/1');
add_line(mdlName, 'G1D_SUPERVISOR/2', 'SIM2REAL_BACKEND/2');
add_line(mdlName, 'G1D_SUPERVISOR/3', 'SIM2REAL_BACKEND/3');
add_line(mdlName, 'G1D_SUPERVISOR/4', 'SIM2REAL_BACKEND/4');

add_block('simulink/Sinks/To Workspace', [mdlName '/Log_q'],   'VariableName', 'g1d_q_meas',   'SaveFormat', 'Array', 'Position', [730 75 810 95]);
add_block('simulink/Sinks/To Workspace', [mdlName '/Log_dq'],  'VariableName', 'g1d_dq_meas',  'SaveFormat', 'Array', 'Position', [730 120 810 140]);
add_block('simulink/Sinks/To Workspace', [mdlName '/Log_tau'], 'VariableName', 'g1d_tau_meas', 'SaveFormat', 'Array', 'Position', [730 165 810 185]);
add_block('simulink/Sinks/To Workspace', [mdlName '/Log_imu'], 'VariableName', 'g1d_imu_quat', 'SaveFormat', 'Array', 'Position', [730 210 810 230]);

add_line(mdlName, 'SIM2REAL_BACKEND/1', 'Log_q/1');
add_line(mdlName, 'SIM2REAL_BACKEND/2', 'Log_dq/1');
add_line(mdlName, 'SIM2REAL_BACKEND/3', 'Log_tau/1');
add_line(mdlName, 'SIM2REAL_BACKEND/4', 'Log_imu/1');

save_system(mdlName, mdlPath);
fprintf('Saved %s\n', mdlPath);
close_system(mdlName, 0);
end

function cleanSub(sub)
blks = find_system(sub, 'SearchDepth', 1);
for k = 1:numel(blks)
    if ~strcmp(blks{k}, sub)
        delete_block(blks{k});
    end
end
lines = find_system(sub, 'FindAll', 'on', 'SearchDepth', 1, 'Type', 'line');
delete_line(lines);
end
