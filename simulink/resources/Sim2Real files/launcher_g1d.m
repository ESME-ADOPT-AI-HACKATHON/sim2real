modelFile = get_param(bdroot, 'FileName');
if isempty(modelFile)
    error('The model Sim2Real_G1D.slx must be saved before running launcher_g1d.');
end

modelFolder = fileparts(char(modelFile));
currentFolder = modelFolder;
resourcesFolder = '';
while true
    [parentFolder, currentName] = fileparts(currentFolder);
    if strcmpi(currentName, 'resources')
        resourcesFolder = currentFolder;
        break;
    end
    if strcmp(parentFolder, currentFolder)
        error('Could not find parent folder named resources starting from: %s', modelFolder);
    end
    currentFolder = parentFolder;
end

xmlSearch = dir(fullfile(resourcesFolder, '**', 'unitree_G1_D.xml'));
if isempty(xmlSearch)
    error('unitree_G1_D.xml not found inside resources: %s', resourcesFolder);
end

mujocoFolder = xmlSearch(1).folder;
xmlFullPath  = fullfile(mujocoFolder, xmlSearch(1).name);

addpath(modelFolder, '-begin');
addpath(mujocoFolder, '-begin');
rehash path;

run(fullfile(modelFolder, 'sim2real_g1d_config.m'));

oldFolder = pwd;
cleanupObj = onCleanup(@() cd(oldFolder));
cd(mujocoFolder);

mj_initbus(xmlFullPath);
ros.slros2.internal.bus.Util.createBusIfNeeded('unitree_hg/LowCmd', bdroot);
ros.slros2.internal.bus.Util.createBusIfNeeded('unitree_hg/LowState', bdroot);

if ~evalin('base', "exist('RUN_MODE','var')")
    RUN_MODE = Simulink.Parameter(0);
    RUN_MODE.CoderInfo.StorageClass = 'SimulinkGlobal';
    assignin('base', 'RUN_MODE', RUN_MODE);
else
    tmpMode = evalin('base', 'RUN_MODE');
    if ~isa(tmpMode, 'Simulink.Parameter')
        RUN_MODE = Simulink.Parameter(tmpMode);
        RUN_MODE.CoderInfo.StorageClass = 'SimulinkGlobal';
        assignin('base', 'RUN_MODE', RUN_MODE);
    end
end

assignin('base', 'xmlFullPath_G1D', xmlFullPath);
assignin('base', 'mujocoFolder_G1D', mujocoFolder);
