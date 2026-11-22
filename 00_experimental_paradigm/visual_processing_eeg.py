#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2022.2.5),
    on juli 13, 2023, at 10:52
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# Use the experiment asset directory for relative paths and participant logs.
import argparse
import os
parser = argparse.ArgumentParser(description="Run the archived PsychoPy EEG experiment.")
parser.add_argument("--project_dir", default=os.path.dirname(os.path.abspath(__file__)),
                    help="Directory containing the stimuli/ experiment assets")
script_path = os.path.abspath(__file__)
project_dir = os.path.abspath(parser.parse_args().project_dir)

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, parallel
from psychopy.constants import (NOT_STARTED, STARTED, PLAYING, PAUSED,
                                STOPPED, FINISHED, PRESSED, RELEASED, FOREVER)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

import psychopy.iohub as io
from psychopy.hardware import keyboard

# Run 'Before Experiment' code from functions
def cross_colour():
    fixation_colour = np.random.choice([1, 0.85], 1,  p = [0.97, 0.03])# p = [0.9875, 0.0125])
    if fixation_colour == 1:
        fixation_colour = np.append(fixation_colour, [1, 1])
    else:
        fixation_colour = np.append(fixation_colour, [0, 0])
    return fixation_colour
    
def recording_conditions():
  if fixation_colour[0] == 1 or fixation_colour == "white":
      if image_this_trial[-11:-4] == "texture":
        condition = 1 # texture
      
      elif image_this_trial[-12:-4] == "original":
        condition = 2 # original
        
      elif image_this_trial[-6:-4] == "fg":
        condition = 3 # object
        
  else:
    condition = 4 # oddball
  
  return condition

def recording_trial_type():
  if fixation_colour[0] == 1 or fixation_colour == "white":
      trial_type = "experiment"
  else:
    trial_type = "catch"

  return trial_type
# Run 'Before Experiment' code from oddball_trials_2
import os


# Ensure that relative paths start from the same directory as this script
_thisDir = project_dir
os.chdir(_thisDir)
# Store info about the experiment session
psychopyVersion = '2022.2.5'
expName = 'visual_processing_eeg'  # from the Builder filename that created this script
expInfo = {
    'participant': 'sub-0',
}
# --- Show participant info dialog --
dlg = gui.DlgFromDict(dictionary=expInfo, sortKeys=False, title=expName)
if dlg.OK == False:
    core.quit()  # user pressed cancel
expInfo['date'] = data.getDateStr()  # add a simple timestamp
expInfo['expName'] = expName
expInfo['psychopyVersion'] = psychopyVersion

# Data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
filename = _thisDir + os.sep + expInfo['participant']

# An ExperimentHandler isn't essential but helps with data saving
thisExp = data.ExperimentHandler(name=expName, version='',
    extraInfo=expInfo, runtimeInfo=None,
    originPath=script_path,
    savePickle=True, saveWideText=True,
    dataFileName=filename)
# save a log file for detail verbose info
logFile = logging.LogFile(filename+'.log', level=logging.EXP)
logging.console.setLevel(logging.WARNING)  # this outputs to the screen, not a file

endExpNow = False  # flag for 'escape' or other condition => quit the exp
frameTolerance = 0.001  # how close to onset before 'same' frame

# Start Code - component code to be run after the window creation

# --- Setup the Window ---
win = visual.Window(
    size=[1920, 1080], fullscr=True, screen=0, 
    winType='pyglet', allowStencil=False,
    monitor='testMonitor', color=[0,0,0], colorSpace='rgb',
    blendMode='avg', useFBO=True, 
    units='height')
win.mouseVisible = False
# store frame rate of monitor if we can measure it
expInfo['frameRate'] = win.getActualFrameRate()
if expInfo['frameRate'] != None:
    frameDur = 1.0 / round(expInfo['frameRate'])
else:
    frameDur = 1.0 / 60.0  # could not measure, so guess
# --- Setup input devices ---
ioConfig = {}

# Setup iohub keyboard
ioConfig['Keyboard'] = dict(use_keymap='psychopy')

ioSession = '1'
if 'session' in expInfo:
    ioSession = str(expInfo['session'])
ioServer = io.launchHubServer(window=win, **ioConfig)
eyetracker = None

# create a default keyboard (e.g. to check for escape)
defaultKeyboard = keyboard.Keyboard(backend='iohub')

# --- Initialize components for Routine "introScreen" ---
welcome_text = visual.TextStim(win=win, name='welcome_text',
    text='Dear participant,\n\nThank you for participating in our study on visual processing. During this experiment, you will be presented with multiple series of images. You are asked to fixate your gaze on area of the fixation cross. When the cross turns pink, you must respond via button press.\n\nDuring the experiment, please try not to move too much or to blink during sequences. There are breaks at the end of every sequence (every 25 seconds) where you can blink or rest your eyes.\n\nYou will first start with a practice block. Please press the button when you are ready to begin.\n',
    font='Open Sans',
    pos=(0, 0), height=0.035, wrapWidth=None, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=0.0);
intro_screen_start_practice = keyboard.Keyboard()
# Run 'Begin Experiment' code from align_welcome_text_left
welcome_text.alignText = "left"
intro_p_port = parallel.ParallelPort(address='0x4050')

# --- Initialize components for Routine "practice_trial" ---
# Run 'Begin Experiment' code from hide_mouse_practice
win.mouseVisible = False

# Run 'Begin Experiment' code from oddball_practice
fixation_colour = "white" # so that first trial is not oddball
key_resp_time = 0.2
beep_duration = 0.1
beep_volume = 0
fixation_practice = visual.ShapeStim(
    win=win, name='fixation_practice', vertices='cross',
    size=(0.05, 0.05),
    ori=0.0, pos=(0, 0), anchor='center',
    lineWidth=0.25,     colorSpace='rgb',  lineColor='white', fillColor='white',
    opacity=None, depth=-2.0, interpolate=True)
image_practice = visual.ImageStim(
    win=win,
    name='image_practice', 
    image='sin', mask=None, anchor='center',
    ori=0.0, pos=(0, 0), size=(0.5, 0.5),
    color=[1,1,1], colorSpace='rgb', opacity=None,
    flipHoriz=False, flipVert=False,
    texRes=128.0, interpolate=True, depth=-3.0)
key_resp_practice = keyboard.Keyboard()
beep_practice = sound.Sound('A', secs=-1, stereo=True, hamming=True,
    name='beep_practice')
beep_practice.setVolume(1.0)

# --- Initialize components for Routine "afterPractice" ---
after_practice_text = visual.TextStim(win=win, name='after_practice_text',
    text='Well done for completing the practice block.',
    font='Open Sans',
    pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=0.0);
key_resp_start_exp = keyboard.Keyboard()
# Run 'Begin Experiment' code from align_text_center
after_practice_text.alignText = "center"

# --- Initialize components for Routine "startBlock" ---
# Run 'Begin Experiment' code from creating_sample_list
block_number = 0

# --- Initialize components for Routine "startSequence" ---
startingSequence = visual.TextStim(win=win, name='startingSequence',
    text='You are about to view a sequence.\n\nPress the button when you’re ready to start. Otherwise it will start automatically after 15 seconds.\n\nGood luck!',
    font='Open Sans',
    pos=(0, 0.1), height=0.05, wrapWidth=None, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=0.0);
countingDown_to_sequence = visual.TextStim(win=win, name='countingDown_to_sequence',
    text='',
    font='Open Sans',
    pos=(0, -0.15), height=0.1, wrapWidth=None, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=-1.0);
key_resp_start_sequence = keyboard.Keyboard()

# --- Initialize components for Routine "selectingImagesThisSequence" ---
# Run 'Begin Experiment' code from selecting_images_this_sequence
startingSequence.alignText = "left"


# --- Initialize components for Routine "trial" ---
# Run 'Begin Experiment' code from hide_mouse_trial
win.mouseVisible = False

# Run 'Begin Experiment' code from oddball_trials
fixation_colour = "white" # so that first trial is not oddball
key_resp_time = 0.2
beep_duration = 0.1
beep_volume = 0
fixation_trial = visual.ShapeStim(
    win=win, name='fixation_trial', vertices='cross',
    size=(0.05, 0.05),
    ori=0.0, pos=(0, 0), anchor='center',
    lineWidth=0.25,     colorSpace='rgb',  lineColor='white', fillColor='white',
    opacity=None, depth=-2.0, interpolate=True)
image_trial = visual.ImageStim(
    win=win,
    name='image_trial', 
    image='sin', mask=None, anchor='center',
    ori=0.0, pos=(0, 0), size=(0.5, 0.5),
    color=[1,1,1], colorSpace='rgb', opacity=None,
    flipHoriz=False, flipVert=False,
    texRes=128.0, interpolate=True, depth=-3.0)
key_resp_trial = keyboard.Keyboard()
beep_trial = sound.Sound('A', secs=-1, stereo=True, hamming=True,
    name='beep_trial')
beep_trial.setVolume(1.0)
image_trial_p_port = parallel.ParallelPort(address='0x4050')

# --- Initialize components for Routine "any_not_displayed" ---

# --- Initialize components for Routine "not_displayed_trial" ---
# Run 'Begin Experiment' code from hide_mouse_trial_2
win.mouseVisible = False

# Run 'Begin Experiment' code from oddball_trials_2
fixation_colour = "white"
key_resp_time = 0.2
beep_duration = 0.1
beep_volume = 0
fixation_trial_2 = visual.ShapeStim(
    win=win, name='fixation_trial_2', vertices='cross',
    size=(0.05, 0.05),
    ori=0.0, pos=(0, 0), anchor='center',
    lineWidth=0.25,     colorSpace='rgb',  lineColor='white', fillColor='white',
    opacity=None, depth=-2.0, interpolate=True)
image_trial_2 = visual.ImageStim(
    win=win,
    name='image_trial_2', 
    image='sin', mask=None, anchor='center',
    ori=0.0, pos=(0, 0), size=(0.5, 0.5),
    color=[1,1,1], colorSpace='rgb', opacity=None,
    flipHoriz=False, flipVert=False,
    texRes=128.0, interpolate=True, depth=-3.0)
image_trial_p_port_2 = parallel.ParallelPort(address='0x4050')

# --- Initialize components for Routine "longerBreak" ---
longerBreakText = visual.TextStim(win=win, name='longerBreakText',
    text=None,
    font='Open Sans',
    pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=0.0);
endLongBreak = keyboard.Keyboard()

# --- Initialize components for Routine "goodbyeScreen" ---
end_text = visual.TextStim(win=win, name='end_text',
    text='Thank you for your participation! The researcher will be with you in a moment.',
    font='Open Sans',
    pos=(0, 0), height=0.05, wrapWidth=None, ori=0.0, 
    color='white', colorSpace='rgb', opacity=None, 
    languageStyle='LTR',
    depth=0.0);
# Run 'Begin Experiment' code from code_2
end_text.alignText = "left"
endExperiment = keyboard.Keyboard()

# Create some handy timers
globalClock = core.Clock()  # to track the time since experiment started
routineTimer = core.Clock()  # to track time remaining of each (possibly non-slip) routine 

# --- Prepare to start Routine "introScreen" ---
continueRoutine = True
routineForceEnded = False
# update component parameters for each repeat
intro_screen_start_practice.keys = []
intro_screen_start_practice.rt = []
_intro_screen_start_practice_allKeys = []
# keep track of which components have finished
introScreenComponents = [welcome_text, intro_screen_start_practice, intro_p_port]
for thisComponent in introScreenComponents:
    thisComponent.tStart = None
    thisComponent.tStop = None
    thisComponent.tStartRefresh = None
    thisComponent.tStopRefresh = None
    if hasattr(thisComponent, 'status'):
        thisComponent.status = NOT_STARTED
# reset timers
t = 0
_timeToFirstFrame = win.getFutureFlipTime(clock="now")
frameN = -1

# --- Run Routine "introScreen" ---
while continueRoutine and routineTimer.getTime() < 60.0:
    # get current time
    t = routineTimer.getTime()
    tThisFlip = win.getFutureFlipTime(clock=routineTimer)
    tThisFlipGlobal = win.getFutureFlipTime(clock=None)
    frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
    # update/draw components on each frame
    
    # *welcome_text* updates
    if welcome_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
        # keep track of start time/frame for later
        welcome_text.frameNStart = frameN  # exact frame index
        welcome_text.tStart = t  # local t and not account for scr refresh
        welcome_text.tStartRefresh = tThisFlipGlobal  # on global time
        win.timeOnFlip(welcome_text, 'tStartRefresh')  # time at next scr refresh
        # add timestamp to datafile
        thisExp.timestampOnFlip(win, 'welcome_text.started')
        welcome_text.setAutoDraw(True)
    if welcome_text.status == STARTED:
        # is it time to stop? (based on global clock, using actual start)
        if tThisFlipGlobal > welcome_text.tStartRefresh + 60-frameTolerance:
            # keep track of stop time/frame for later
            welcome_text.tStop = t  # not accounting for scr refresh
            welcome_text.frameNStop = frameN  # exact frame index
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'welcome_text.stopped')
            welcome_text.setAutoDraw(False)
    
    # *intro_screen_start_practice* updates
    waitOnFlip = False
    if intro_screen_start_practice.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
        # keep track of start time/frame for later
        intro_screen_start_practice.frameNStart = frameN  # exact frame index
        intro_screen_start_practice.tStart = t  # local t and not account for scr refresh
        intro_screen_start_practice.tStartRefresh = tThisFlipGlobal  # on global time
        win.timeOnFlip(intro_screen_start_practice, 'tStartRefresh')  # time at next scr refresh
        # add timestamp to datafile
        thisExp.timestampOnFlip(win, 'intro_screen_start_practice.started')
        intro_screen_start_practice.status = STARTED
        # keyboard checking is just starting
        waitOnFlip = True
        win.callOnFlip(intro_screen_start_practice.clock.reset)  # t=0 on next screen flip
        win.callOnFlip(intro_screen_start_practice.clearEvents, eventType='keyboard')  # clear events on next screen flip
    if intro_screen_start_practice.status == STARTED:
        # is it time to stop? (based on global clock, using actual start)
        if tThisFlipGlobal > intro_screen_start_practice.tStartRefresh + 60-frameTolerance:
            # keep track of stop time/frame for later
            intro_screen_start_practice.tStop = t  # not accounting for scr refresh
            intro_screen_start_practice.frameNStop = frameN  # exact frame index
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'intro_screen_start_practice.stopped')
            intro_screen_start_practice.status = FINISHED
    if intro_screen_start_practice.status == STARTED and not waitOnFlip:
        theseKeys = intro_screen_start_practice.getKeys(keyList=['space'], waitRelease=False)
        _intro_screen_start_practice_allKeys.extend(theseKeys)
        if len(_intro_screen_start_practice_allKeys):
            intro_screen_start_practice.keys = _intro_screen_start_practice_allKeys[-1].name  # just the last key pressed
            intro_screen_start_practice.rt = _intro_screen_start_practice_allKeys[-1].rt
            # a response ends the routine
            continueRoutine = False
    # *intro_p_port* updates
    if intro_p_port.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
        # keep track of start time/frame for later
        intro_p_port.frameNStart = frameN  # exact frame index
        intro_p_port.tStart = t  # local t and not account for scr refresh
        intro_p_port.tStartRefresh = tThisFlipGlobal  # on global time
        win.timeOnFlip(intro_p_port, 'tStartRefresh')  # time at next scr refresh
        # add timestamp to datafile
        thisExp.timestampOnFlip(win, 'intro_p_port.started')
        intro_p_port.status = STARTED
        win.callOnFlip(intro_p_port.setData, int(5))
    if intro_p_port.status == STARTED:
        if frameN >= (intro_p_port.frameNStart + 1):
            # keep track of stop time/frame for later
            intro_p_port.tStop = t  # not accounting for scr refresh
            intro_p_port.frameNStop = frameN  # exact frame index
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'intro_p_port.stopped')
            intro_p_port.status = FINISHED
            win.callOnFlip(intro_p_port.setData, int())
    
    # check for quit (typically the Esc key)
    if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
        core.quit()
    
    # check if all components have finished
    if not continueRoutine:  # a component has requested a forced-end of Routine
        routineForceEnded = True
        break
    continueRoutine = False  # will revert to True if at least one component still running
    for thisComponent in introScreenComponents:
        if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
            continueRoutine = True
            break  # at least one component has not yet finished
    
    # refresh the screen
    if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
        win.flip()

# --- Ending Routine "introScreen" ---
for thisComponent in introScreenComponents:
    if hasattr(thisComponent, "setAutoDraw"):
        thisComponent.setAutoDraw(False)
# check responses
if intro_screen_start_practice.keys in ['', [], None]:  # No response was made
    intro_screen_start_practice.keys = None
thisExp.addData('intro_screen_start_practice.keys',intro_screen_start_practice.keys)
if intro_screen_start_practice.keys != None:  # we had a response
    thisExp.addData('intro_screen_start_practice.rt', intro_screen_start_practice.rt)
thisExp.nextEntry()
if intro_p_port.status == STARTED:
    win.callOnFlip(intro_p_port.setData, int())
# using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
if routineForceEnded:
    routineTimer.reset()
else:
    routineTimer.addTime(-60.000000)

# set up handler to look after randomisation of conditions etc
trialsPracticeSequence = data.TrialHandler(nReps=1.0, method='random', 
    extraInfo=expInfo, originPath=-1,
    trialList=data.importConditions('stimuli/practice_conditions.xlsx', selection='1:120'),
    seed=None, name='trialsPracticeSequence')
thisExp.addLoop(trialsPracticeSequence)  # add the loop to the experiment
thisTrialsPracticeSequence = trialsPracticeSequence.trialList[0]  # so we can initialise stimuli with some values
# abbreviate parameter names if possible (e.g. rgb = thisTrialsPracticeSequence.rgb)
if thisTrialsPracticeSequence != None:
    for paramName in thisTrialsPracticeSequence:
        exec('{} = thisTrialsPracticeSequence[paramName]'.format(paramName))

for thisTrialsPracticeSequence in trialsPracticeSequence:
    currentLoop = trialsPracticeSequence
    # abbreviate parameter names if possible (e.g. rgb = thisTrialsPracticeSequence.rgb)
    if thisTrialsPracticeSequence != None:
        for paramName in thisTrialsPracticeSequence:
            exec('{} = thisTrialsPracticeSequence[paramName]'.format(paramName))
    
    # --- Prepare to start Routine "practice_trial" ---
    continueRoutine = True
    routineForceEnded = False
    # update component parameters for each repeat
    # Run 'Begin Routine' code from oddball_practice
    fixation_colour = cross_colour()
    fixation_duration = 0.1
    accuracy = 99
    beep_onset = 0
    key_resp_time = 0.2
    beep_volume = 0
    condition = recording_conditions()
    trial_type = recording_trial_type()
    #key_resp_trigger = 10
    
    if fixation_colour[0] != [1]:
        fixation_trigger = 7
        image_practice.setImage(None)
        fixation_duration = 1
        key_resp_time = 1
        beep_onset = 0.75
    fixation_practice.setFillColor(fixation_colour)
    fixation_practice.setLineColor(fixation_colour)
    image_practice.setImage(image_this_trial)
    key_resp_practice.keys = []
    key_resp_practice.rt = []
    _key_resp_practice_allKeys = []
    beep_practice.setSound('A', secs=beep_duration, hamming=True)
    beep_practice.setVolume(beep_volume, log=False)
    # keep track of which components have finished
    practice_trialComponents = [fixation_practice, image_practice, key_resp_practice, beep_practice]
    for thisComponent in practice_trialComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "practice_trial" ---
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        # Run 'Each Frame' code from oddball_practice
        if fixation_colour[0] != [1]:
            if frameN > 45:
                    beep_volume = 3
        
        # *fixation_practice* updates
        if fixation_practice.status == NOT_STARTED and tThisFlip >= 0-frameTolerance:
            # keep track of start time/frame for later
            fixation_practice.frameNStart = frameN  # exact frame index
            fixation_practice.tStart = t  # local t and not account for scr refresh
            fixation_practice.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(fixation_practice, 'tStartRefresh')  # time at next scr refresh
            fixation_practice.setAutoDraw(True)
        if fixation_practice.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > fixation_practice.tStartRefresh + fixation_duration-frameTolerance:
                # keep track of stop time/frame for later
                fixation_practice.tStop = t  # not accounting for scr refresh
                fixation_practice.frameNStop = frameN  # exact frame index
                fixation_practice.setAutoDraw(False)
        
        # *image_practice* updates
        if image_practice.status == NOT_STARTED and tThisFlip >= 0.1-frameTolerance:
            # keep track of start time/frame for later
            image_practice.frameNStart = frameN  # exact frame index
            image_practice.tStart = t  # local t and not account for scr refresh
            image_practice.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(image_practice, 'tStartRefresh')  # time at next scr refresh
            image_practice.setAutoDraw(True)
        if image_practice.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > image_practice.tStartRefresh + 0.1-frameTolerance:
                # keep track of stop time/frame for later
                image_practice.tStop = t  # not accounting for scr refresh
                image_practice.frameNStop = frameN  # exact frame index
                image_practice.setAutoDraw(False)
        
        # *key_resp_practice* updates
        waitOnFlip = False
        if key_resp_practice.status == NOT_STARTED and tThisFlip >= 0-frameTolerance:
            # keep track of start time/frame for later
            key_resp_practice.frameNStart = frameN  # exact frame index
            key_resp_practice.tStart = t  # local t and not account for scr refresh
            key_resp_practice.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(key_resp_practice, 'tStartRefresh')  # time at next scr refresh
            key_resp_practice.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(key_resp_practice.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(key_resp_practice.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if key_resp_practice.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > key_resp_practice.tStartRefresh + key_resp_time-frameTolerance:
                # keep track of stop time/frame for later
                key_resp_practice.tStop = t  # not accounting for scr refresh
                key_resp_practice.frameNStop = frameN  # exact frame index
                key_resp_practice.status = FINISHED
        if key_resp_practice.status == STARTED and not waitOnFlip:
            theseKeys = key_resp_practice.getKeys(keyList=['space'], waitRelease=False)
            _key_resp_practice_allKeys.extend(theseKeys)
            if len(_key_resp_practice_allKeys):
                key_resp_practice.keys = _key_resp_practice_allKeys[-1].name  # just the last key pressed
                key_resp_practice.rt = _key_resp_practice_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        # start/stop beep_practice
        beep_practice.setVolume(beep_volume, log=False)
        if beep_practice.status == NOT_STARTED and tThisFlip >= beep_onset-frameTolerance:
            # keep track of start time/frame for later
            beep_practice.frameNStart = frameN  # exact frame index
            beep_practice.tStart = t  # local t and not account for scr refresh
            beep_practice.tStartRefresh = tThisFlipGlobal  # on global time
            beep_practice.play(when=win)  # sync with win flip
        if beep_practice.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > beep_practice.tStartRefresh + beep_duration-frameTolerance:
                # keep track of stop time/frame for later
                beep_practice.tStop = t  # not accounting for scr refresh
                beep_practice.frameNStop = frameN  # exact frame index
                beep_practice.stop()
        
        # check for quit (typically the Esc key)
        if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
            core.quit()
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in practice_trialComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "practice_trial" ---
    for thisComponent in practice_trialComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # Run 'End Routine' code from oddball_practice
    if fixation_colour[0] != [1]: # oddball trials
        if key_resp_practice.keys == "space": # did they respond?
            accuracy = 1
        else:
            accuracy = 0
            
    trialsPracticeSequence.addData('stimuli_name', image_this_trial)
    trialsPracticeSequence.addData('trial_type', trial_type)
    trialsPracticeSequence.addData('accuracy', accuracy)
    trialsPracticeSequence.addData('fixation_colour', fixation_colour)
    trialsPracticeSequence.addData('beep_onset', beep_onset)
    
    
    # check responses
    if key_resp_practice.keys in ['', [], None]:  # No response was made
        key_resp_practice.keys = None
    trialsPracticeSequence.addData('key_resp_practice.keys',key_resp_practice.keys)
    if key_resp_practice.keys != None:  # we had a response
        trialsPracticeSequence.addData('key_resp_practice.rt', key_resp_practice.rt)
    beep_practice.stop()  # ensure sound has stopped at end of routine
    # the Routine "practice_trial" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    thisExp.nextEntry()
    
# completed 1.0 repeats of 'trialsPracticeSequence'


# --- Prepare to start Routine "afterPractice" ---
continueRoutine = True
routineForceEnded = False
# update component parameters for each repeat
key_resp_start_exp.keys = []
key_resp_start_exp.rt = []
_key_resp_start_exp_allKeys = []
# keep track of which components have finished
afterPracticeComponents = [after_practice_text, key_resp_start_exp]
for thisComponent in afterPracticeComponents:
    thisComponent.tStart = None
    thisComponent.tStop = None
    thisComponent.tStartRefresh = None
    thisComponent.tStopRefresh = None
    if hasattr(thisComponent, 'status'):
        thisComponent.status = NOT_STARTED
# reset timers
t = 0
_timeToFirstFrame = win.getFutureFlipTime(clock="now")
frameN = -1

# --- Run Routine "afterPractice" ---
while continueRoutine and routineTimer.getTime() < 120.0:
    # get current time
    t = routineTimer.getTime()
    tThisFlip = win.getFutureFlipTime(clock=routineTimer)
    tThisFlipGlobal = win.getFutureFlipTime(clock=None)
    frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
    # update/draw components on each frame
    
    # *after_practice_text* updates
    if after_practice_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
        # keep track of start time/frame for later
        after_practice_text.frameNStart = frameN  # exact frame index
        after_practice_text.tStart = t  # local t and not account for scr refresh
        after_practice_text.tStartRefresh = tThisFlipGlobal  # on global time
        win.timeOnFlip(after_practice_text, 'tStartRefresh')  # time at next scr refresh
        # add timestamp to datafile
        thisExp.timestampOnFlip(win, 'after_practice_text.started')
        after_practice_text.setAutoDraw(True)
    if after_practice_text.status == STARTED:
        # is it time to stop? (based on global clock, using actual start)
        if tThisFlipGlobal > after_practice_text.tStartRefresh + 120-frameTolerance:
            # keep track of stop time/frame for later
            after_practice_text.tStop = t  # not accounting for scr refresh
            after_practice_text.frameNStop = frameN  # exact frame index
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'after_practice_text.stopped')
            after_practice_text.setAutoDraw(False)
    
    # *key_resp_start_exp* updates
    waitOnFlip = False
    if key_resp_start_exp.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
        # keep track of start time/frame for later
        key_resp_start_exp.frameNStart = frameN  # exact frame index
        key_resp_start_exp.tStart = t  # local t and not account for scr refresh
        key_resp_start_exp.tStartRefresh = tThisFlipGlobal  # on global time
        win.timeOnFlip(key_resp_start_exp, 'tStartRefresh')  # time at next scr refresh
        # add timestamp to datafile
        thisExp.timestampOnFlip(win, 'key_resp_start_exp.started')
        key_resp_start_exp.status = STARTED
        # keyboard checking is just starting
        waitOnFlip = True
        win.callOnFlip(key_resp_start_exp.clock.reset)  # t=0 on next screen flip
        win.callOnFlip(key_resp_start_exp.clearEvents, eventType='keyboard')  # clear events on next screen flip
    if key_resp_start_exp.status == STARTED:
        # is it time to stop? (based on global clock, using actual start)
        if tThisFlipGlobal > key_resp_start_exp.tStartRefresh + 120-frameTolerance:
            # keep track of stop time/frame for later
            key_resp_start_exp.tStop = t  # not accounting for scr refresh
            key_resp_start_exp.frameNStop = frameN  # exact frame index
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'key_resp_start_exp.stopped')
            key_resp_start_exp.status = FINISHED
    if key_resp_start_exp.status == STARTED and not waitOnFlip:
        theseKeys = key_resp_start_exp.getKeys(keyList=['space'], waitRelease=False)
        _key_resp_start_exp_allKeys.extend(theseKeys)
        if len(_key_resp_start_exp_allKeys):
            key_resp_start_exp.keys = _key_resp_start_exp_allKeys[-1].name  # just the last key pressed
            key_resp_start_exp.rt = _key_resp_start_exp_allKeys[-1].rt
            # a response ends the routine
            continueRoutine = False
    
    # check for quit (typically the Esc key)
    if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
        core.quit()
    
    # check if all components have finished
    if not continueRoutine:  # a component has requested a forced-end of Routine
        routineForceEnded = True
        break
    continueRoutine = False  # will revert to True if at least one component still running
    for thisComponent in afterPracticeComponents:
        if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
            continueRoutine = True
            break  # at least one component has not yet finished
    
    # refresh the screen
    if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
        win.flip()

# --- Ending Routine "afterPractice" ---
for thisComponent in afterPracticeComponents:
    if hasattr(thisComponent, "setAutoDraw"):
        thisComponent.setAutoDraw(False)
# check responses
if key_resp_start_exp.keys in ['', [], None]:  # No response was made
    key_resp_start_exp.keys = None
thisExp.addData('key_resp_start_exp.keys',key_resp_start_exp.keys)
if key_resp_start_exp.keys != None:  # we had a response
    thisExp.addData('key_resp_start_exp.rt', key_resp_start_exp.rt)
thisExp.nextEntry()
# using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
if routineForceEnded:
    routineTimer.reset()
else:
    routineTimer.addTime(-120.000000)

# set up handler to look after randomisation of conditions etc
resetSampleList = data.TrialHandler(nReps=20.0, method='random', 
    extraInfo=expInfo, originPath=-1,
    trialList=[None],
    seed=None, name='resetSampleList')
thisExp.addLoop(resetSampleList)  # add the loop to the experiment
thisResetSampleList = resetSampleList.trialList[0]  # so we can initialise stimuli with some values
# abbreviate parameter names if possible (e.g. rgb = thisResetSampleList.rgb)
if thisResetSampleList != None:
    for paramName in thisResetSampleList:
        exec('{} = thisResetSampleList[paramName]'.format(paramName))

for thisResetSampleList in resetSampleList:
    currentLoop = resetSampleList
    # abbreviate parameter names if possible (e.g. rgb = thisResetSampleList.rgb)
    if thisResetSampleList != None:
        for paramName in thisResetSampleList:
            exec('{} = thisResetSampleList[paramName]'.format(paramName))
    
    # --- Prepare to start Routine "startBlock" ---
    continueRoutine = True
    routineForceEnded = False
    # update component parameters for each repeat
    # Run 'Begin Routine' code from creating_sample_list
    fullList = np.arange(0,600,1)
    print("---------------------")
    print("Starting block", block_number+1, "of 20")
    print("---------------------")
    
    # keep track of which components have finished
    startBlockComponents = []
    for thisComponent in startBlockComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "startBlock" ---
    while continueRoutine:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # check for quit (typically the Esc key)
        if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
            core.quit()
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in startBlockComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "startBlock" ---
    for thisComponent in startBlockComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # the Routine "startBlock" was not non-slip safe, so reset the non-slip timer
    routineTimer.reset()
    
    # set up handler to look after randomisation of conditions etc
    block = data.TrialHandler(nReps=5.0, method='random', 
        extraInfo=expInfo, originPath=-1,
        trialList=[None],
        seed=None, name='block')
    thisExp.addLoop(block)  # add the loop to the experiment
    thisBlock = block.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisBlock.rgb)
    if thisBlock != None:
        for paramName in thisBlock:
            exec('{} = thisBlock[paramName]'.format(paramName))
    
    for thisBlock in block:
        currentLoop = block
        # abbreviate parameter names if possible (e.g. rgb = thisBlock.rgb)
        if thisBlock != None:
            for paramName in thisBlock:
                exec('{} = thisBlock[paramName]'.format(paramName))
        
        # set up handler to look after randomisation of conditions etc
        countdown = data.TrialHandler(nReps=1.0, method='sequential', 
            extraInfo=expInfo, originPath=-1,
            trialList=data.importConditions('stimuli/countdown.xlsx'),
            seed=None, name='countdown')
        thisExp.addLoop(countdown)  # add the loop to the experiment
        thisCountdown = countdown.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisCountdown.rgb)
        if thisCountdown != None:
            for paramName in thisCountdown:
                exec('{} = thisCountdown[paramName]'.format(paramName))
        
        for thisCountdown in countdown:
            currentLoop = countdown
            # abbreviate parameter names if possible (e.g. rgb = thisCountdown.rgb)
            if thisCountdown != None:
                for paramName in thisCountdown:
                    exec('{} = thisCountdown[paramName]'.format(paramName))
            
            # --- Prepare to start Routine "startSequence" ---
            continueRoutine = True
            routineForceEnded = False
            # update component parameters for each repeat
            countingDown_to_sequence.setText(countdownSeconds)
            key_resp_start_sequence.keys = []
            key_resp_start_sequence.rt = []
            _key_resp_start_sequence_allKeys = []
            # keep track of which components have finished
            startSequenceComponents = [startingSequence, countingDown_to_sequence, key_resp_start_sequence]
            for thisComponent in startSequenceComponents:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "startSequence" ---
            while continueRoutine and routineTimer.getTime() < 1.0:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *startingSequence* updates
                if startingSequence.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    startingSequence.frameNStart = frameN  # exact frame index
                    startingSequence.tStart = t  # local t and not account for scr refresh
                    startingSequence.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(startingSequence, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'startingSequence.started')
                    startingSequence.setAutoDraw(True)
                if startingSequence.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > startingSequence.tStartRefresh + 1-frameTolerance:
                        # keep track of stop time/frame for later
                        startingSequence.tStop = t  # not accounting for scr refresh
                        startingSequence.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'startingSequence.stopped')
                        startingSequence.setAutoDraw(False)
                
                # *countingDown_to_sequence* updates
                if countingDown_to_sequence.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    countingDown_to_sequence.frameNStart = frameN  # exact frame index
                    countingDown_to_sequence.tStart = t  # local t and not account for scr refresh
                    countingDown_to_sequence.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(countingDown_to_sequence, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'countingDown_to_sequence.started')
                    countingDown_to_sequence.setAutoDraw(True)
                if countingDown_to_sequence.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > countingDown_to_sequence.tStartRefresh + 1.0-frameTolerance:
                        # keep track of stop time/frame for later
                        countingDown_to_sequence.tStop = t  # not accounting for scr refresh
                        countingDown_to_sequence.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'countingDown_to_sequence.stopped')
                        countingDown_to_sequence.setAutoDraw(False)
                
                # *key_resp_start_sequence* updates
                waitOnFlip = False
                if key_resp_start_sequence.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    key_resp_start_sequence.frameNStart = frameN  # exact frame index
                    key_resp_start_sequence.tStart = t  # local t and not account for scr refresh
                    key_resp_start_sequence.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_resp_start_sequence, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp_start_sequence.started')
                    key_resp_start_sequence.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_resp_start_sequence.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_resp_start_sequence.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_resp_start_sequence.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > key_resp_start_sequence.tStartRefresh + 1-frameTolerance:
                        # keep track of stop time/frame for later
                        key_resp_start_sequence.tStop = t  # not accounting for scr refresh
                        key_resp_start_sequence.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'key_resp_start_sequence.stopped')
                        key_resp_start_sequence.status = FINISHED
                if key_resp_start_sequence.status == STARTED and not waitOnFlip:
                    theseKeys = key_resp_start_sequence.getKeys(keyList=['space'], waitRelease=False)
                    _key_resp_start_sequence_allKeys.extend(theseKeys)
                    if len(_key_resp_start_sequence_allKeys):
                        key_resp_start_sequence.keys = _key_resp_start_sequence_allKeys[-1].name  # just the last key pressed
                        key_resp_start_sequence.rt = _key_resp_start_sequence_allKeys[-1].rt
                        # a response ends the routine
                        continueRoutine = False
                # Run 'Each Frame' code from press_to_end_countdown
                if key_resp_start_sequence.keys == "space":
                    countdown.finished = True
                
                # check for quit (typically the Esc key)
                if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
                    core.quit()
                
                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in startSequenceComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "startSequence" ---
            for thisComponent in startSequenceComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # check responses
            if key_resp_start_sequence.keys in ['', [], None]:  # No response was made
                key_resp_start_sequence.keys = None
            countdown.addData('key_resp_start_sequence.keys',key_resp_start_sequence.keys)
            if key_resp_start_sequence.keys != None:  # we had a response
                countdown.addData('key_resp_start_sequence.rt', key_resp_start_sequence.rt)
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-1.000000)
            thisExp.nextEntry()
            
        # completed 1.0 repeats of 'countdown'
        
        
        # --- Prepare to start Routine "selectingImagesThisSequence" ---
        continueRoutine = True
        routineForceEnded = False
        # update component parameters for each repeat
        # Run 'Begin Routine' code from selecting_images_this_sequence
        trial_number = 0
        not_displayed = np.array([])
        not_displayed_nreps = 1
        # keep track of which components have finished
        selectingImagesThisSequenceComponents = []
        for thisComponent in selectingImagesThisSequenceComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "selectingImagesThisSequence" ---
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # check for quit (typically the Esc key)
            if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
                core.quit()
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in selectingImagesThisSequenceComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "selectingImagesThisSequence" ---
        for thisComponent in selectingImagesThisSequenceComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # Run 'End Routine' code from selecting_images_this_sequence
        selectedRows = np.random.choice(fullList, 120, replace = False)
        keeping_track = selectedRows
        fullList = np.setdiff1d(fullList, selectedRows)
        # the Routine "selectingImagesThisSequence" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # set up handler to look after randomisation of conditions etc
        trials = data.TrialHandler(nReps=1.0, method='random', 
            extraInfo=expInfo, originPath=-1,
            trialList=data.importConditions('stimuli/conditions.xlsx', selection=selectedRows),
            seed=None, name='trials')
        thisExp.addLoop(trials)  # add the loop to the experiment
        thisTrial = trials.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
        if thisTrial != None:
            for paramName in thisTrial:
                exec('{} = thisTrial[paramName]'.format(paramName))
        
        for thisTrial in trials:
            currentLoop = trials
            # abbreviate parameter names if possible (e.g. rgb = thisTrial.rgb)
            if thisTrial != None:
                for paramName in thisTrial:
                    exec('{} = thisTrial[paramName]'.format(paramName))
            
            # --- Prepare to start Routine "trial" ---
            continueRoutine = True
            routineForceEnded = False
            # update component parameters for each repeat
            # Run 'Begin Routine' code from oddball_trials
            fixation_colour = cross_colour()
            fixation_duration = 0.1
            accuracy = 99
            beep_onset = 0
            key_resp_time = 0.2
            beep_volume = 0
            beep_trigger = 8
            condition = recording_conditions()
            trial_type = recording_trial_type()
            
            if fixation_colour[0] != [1]:
                not_displayed = np.append(not_displayed, image_this_trial)
                image_trial.setImage(None)
                fixation_duration = 1
                key_resp_time = 1
                beep_onset = 0.75
            
            trial_number = trial_number + 1
            
            fixation_trial.setFillColor(fixation_colour)
            fixation_trial.setLineColor(fixation_colour)
            image_trial.setImage(image_this_trial)
            key_resp_trial.keys = []
            key_resp_trial.rt = []
            _key_resp_trial_allKeys = []
            beep_trial.setSound('A', secs=beep_duration, hamming=True)
            beep_trial.setVolume(beep_volume, log=False)
            # keep track of which components have finished
            trialComponents = [fixation_trial, image_trial, key_resp_trial, beep_trial, image_trial_p_port]
            for thisComponent in trialComponents:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "trial" ---
            while continueRoutine:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                # Run 'Each Frame' code from oddball_trials
                if fixation_colour[0] != [1]:
                    if frameN > 45:
                            beep_volume = 3
                
                # *fixation_trial* updates
                if fixation_trial.status == NOT_STARTED and tThisFlip >= 0-frameTolerance:
                    # keep track of start time/frame for later
                    fixation_trial.frameNStart = frameN  # exact frame index
                    fixation_trial.tStart = t  # local t and not account for scr refresh
                    fixation_trial.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(fixation_trial, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_trial.started')
                    fixation_trial.setAutoDraw(True)
                if fixation_trial.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > fixation_trial.tStartRefresh + fixation_duration-frameTolerance:
                        # keep track of stop time/frame for later
                        fixation_trial.tStop = t  # not accounting for scr refresh
                        fixation_trial.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'fixation_trial.stopped')
                        fixation_trial.setAutoDraw(False)
                
                # *image_trial* updates
                if image_trial.status == NOT_STARTED and tThisFlip >= 0.1-frameTolerance:
                    # keep track of start time/frame for later
                    image_trial.frameNStart = frameN  # exact frame index
                    image_trial.tStart = t  # local t and not account for scr refresh
                    image_trial.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(image_trial, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_trial.started')
                    image_trial.setAutoDraw(True)
                if image_trial.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > image_trial.tStartRefresh + 0.1-frameTolerance:
                        # keep track of stop time/frame for later
                        image_trial.tStop = t  # not accounting for scr refresh
                        image_trial.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'image_trial.stopped')
                        image_trial.setAutoDraw(False)
                
                # *key_resp_trial* updates
                waitOnFlip = False
                if key_resp_trial.status == NOT_STARTED and tThisFlip >= 0-frameTolerance:
                    # keep track of start time/frame for later
                    key_resp_trial.frameNStart = frameN  # exact frame index
                    key_resp_trial.tStart = t  # local t and not account for scr refresh
                    key_resp_trial.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_resp_trial, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_resp_trial.started')
                    key_resp_trial.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_resp_trial.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_resp_trial.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_resp_trial.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > key_resp_trial.tStartRefresh + fixation_duration-frameTolerance:
                        # keep track of stop time/frame for later
                        key_resp_trial.tStop = t  # not accounting for scr refresh
                        key_resp_trial.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'key_resp_trial.stopped')
                        key_resp_trial.status = FINISHED
                if key_resp_trial.status == STARTED and not waitOnFlip:
                    theseKeys = key_resp_trial.getKeys(keyList=['space'], waitRelease=False)
                    _key_resp_trial_allKeys.extend(theseKeys)
                    if len(_key_resp_trial_allKeys):
                        key_resp_trial.keys = _key_resp_trial_allKeys[-1].name  # just the last key pressed
                        key_resp_trial.rt = _key_resp_trial_allKeys[-1].rt
                        # a response ends the routine
                        continueRoutine = False
                # start/stop beep_trial
                beep_trial.setVolume(beep_volume, log=False)
                if beep_trial.status == NOT_STARTED and tThisFlip >= beep_onset-frameTolerance:
                    # keep track of start time/frame for later
                    beep_trial.frameNStart = frameN  # exact frame index
                    beep_trial.tStart = t  # local t and not account for scr refresh
                    beep_trial.tStartRefresh = tThisFlipGlobal  # on global time
                    # add timestamp to datafile
                    thisExp.addData('beep_trial.started', tThisFlipGlobal)
                    beep_trial.play(when=win)  # sync with win flip
                if beep_trial.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > beep_trial.tStartRefresh + beep_duration-frameTolerance:
                        # keep track of stop time/frame for later
                        beep_trial.tStop = t  # not accounting for scr refresh
                        beep_trial.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'beep_trial.stopped')
                        beep_trial.stop()
                # *image_trial_p_port* updates
                if image_trial_p_port.status == NOT_STARTED and tThisFlip >= 0.1-frameTolerance:
                    # keep track of start time/frame for later
                    image_trial_p_port.frameNStart = frameN  # exact frame index
                    image_trial_p_port.tStart = t  # local t and not account for scr refresh
                    image_trial_p_port.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(image_trial_p_port, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_trial_p_port.started')
                    image_trial_p_port.status = STARTED
                    win.callOnFlip(image_trial_p_port.setData, int(condition))
                if image_trial_p_port.status == STARTED:
                    if frameN >= (image_trial_p_port.frameNStart + 1):
                        # keep track of stop time/frame for later
                        image_trial_p_port.tStop = t  # not accounting for scr refresh
                        image_trial_p_port.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'image_trial_p_port.stopped')
                        image_trial_p_port.status = FINISHED
                        win.callOnFlip(image_trial_p_port.setData, int())
                
                # check for quit (typically the Esc key)
                if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
                    core.quit()
                
                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in trialComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "trial" ---
            for thisComponent in trialComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # Run 'End Routine' code from oddball_trials
            if fixation_colour[0] != [1]: # oddball trials
                if key_resp_trial.keys == "space": # did they respond?
                    accuracy = 1
                else:
                    accuracy = 0
            
            trials.addData('trial_type', trial_type)
            trials.addData('accuracy', accuracy)
            trials.addData("condition", condition)
            trials.addData('fixation_colour', fixation_colour)
            trials.addData('beep_volume', beep_volume)
            
            
            # check responses
            if key_resp_trial.keys in ['', [], None]:  # No response was made
                key_resp_trial.keys = None
            trials.addData('key_resp_trial.keys',key_resp_trial.keys)
            if key_resp_trial.keys != None:  # we had a response
                trials.addData('key_resp_trial.rt', key_resp_trial.rt)
            beep_trial.stop()  # ensure sound has stopped at end of routine
            if image_trial_p_port.status == STARTED:
                win.callOnFlip(image_trial_p_port.setData, int())
            # the Routine "trial" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            thisExp.nextEntry()
            
        # completed 1.0 repeats of 'trials'
        
        
        # --- Prepare to start Routine "any_not_displayed" ---
        continueRoutine = True
        routineForceEnded = False
        # update component parameters for each repeat
        # Run 'Begin Routine' code from code
        #not_displayed = np.array(['stimuli/graffiti_17s_fg.jpg', 'stimuli/penguin_14s_texture.jpg', 'stimuli/bobsled_14s_original.jpg', 'stimuli/cufflink_16s_texture.jpg', 'stimuli/hairbrush_13s_fg.jpg'])
        if len(not_displayed) > 0:
            not_displayed_nreps = 1
        else:
            not_displayed_nreps = 0
        
        #not_displayed = not_displayed + 1
        print(not_displayed)
        trial_number = 0
        
        
        # keep track of which components have finished
        any_not_displayedComponents = []
        for thisComponent in any_not_displayedComponents:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "any_not_displayed" ---
        while continueRoutine:
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # check for quit (typically the Esc key)
            if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
                core.quit()
            
            # check if all components have finished
            if not continueRoutine:  # a component has requested a forced-end of Routine
                routineForceEnded = True
                break
            continueRoutine = False  # will revert to True if at least one component still running
            for thisComponent in any_not_displayedComponents:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "any_not_displayed" ---
        for thisComponent in any_not_displayedComponents:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # the Routine "any_not_displayed" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # set up handler to look after randomisation of conditions etc
        not_displayed_loop = data.TrialHandler(nReps=len(not_displayed), method='random', 
            extraInfo=expInfo, originPath=-1,
            trialList=[None],
            seed=None, name='not_displayed_loop')
        thisExp.addLoop(not_displayed_loop)  # add the loop to the experiment
        thisNot_displayed_loop = not_displayed_loop.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisNot_displayed_loop.rgb)
        if thisNot_displayed_loop != None:
            for paramName in thisNot_displayed_loop:
                exec('{} = thisNot_displayed_loop[paramName]'.format(paramName))
        
        for thisNot_displayed_loop in not_displayed_loop:
            currentLoop = not_displayed_loop
            # abbreviate parameter names if possible (e.g. rgb = thisNot_displayed_loop.rgb)
            if thisNot_displayed_loop != None:
                for paramName in thisNot_displayed_loop:
                    exec('{} = thisNot_displayed_loop[paramName]'.format(paramName))
            
            # --- Prepare to start Routine "not_displayed_trial" ---
            continueRoutine = True
            routineForceEnded = False
            # update component parameters for each repeat
            # Run 'Begin Routine' code from oddball_trials_2
            fixation_colour = "white" # no catch trials
            fixation_duration = 0.1
            accuracy = 99
            beep_onset = 0
            key_resp_time = 0.2
            beep_volume = 0
            
            for image in not_displayed:
                image_path = os.path.abspath(not_displayed[trial_number])
                image_this_trial = not_displayed[trial_number]
            condition = recording_conditions()
            trial_type = recording_trial_type()
            fixation_trial_2.setFillColor('white')
            fixation_trial_2.setLineColor('white')
            image_trial_2.setImage(image_path)
            # keep track of which components have finished
            not_displayed_trialComponents = [fixation_trial_2, image_trial_2, image_trial_p_port_2]
            for thisComponent in not_displayed_trialComponents:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "not_displayed_trial" ---
            while continueRoutine and routineTimer.getTime() < 0.2:
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *fixation_trial_2* updates
                if fixation_trial_2.status == NOT_STARTED and tThisFlip >= 0-frameTolerance:
                    # keep track of start time/frame for later
                    fixation_trial_2.frameNStart = frameN  # exact frame index
                    fixation_trial_2.tStart = t  # local t and not account for scr refresh
                    fixation_trial_2.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(fixation_trial_2, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fixation_trial_2.started')
                    fixation_trial_2.setAutoDraw(True)
                if fixation_trial_2.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > fixation_trial_2.tStartRefresh + 0.1-frameTolerance:
                        # keep track of stop time/frame for later
                        fixation_trial_2.tStop = t  # not accounting for scr refresh
                        fixation_trial_2.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'fixation_trial_2.stopped')
                        fixation_trial_2.setAutoDraw(False)
                
                # *image_trial_2* updates
                if image_trial_2.status == NOT_STARTED and tThisFlip >= 0.1-frameTolerance:
                    # keep track of start time/frame for later
                    image_trial_2.frameNStart = frameN  # exact frame index
                    image_trial_2.tStart = t  # local t and not account for scr refresh
                    image_trial_2.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(image_trial_2, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_trial_2.started')
                    image_trial_2.setAutoDraw(True)
                if image_trial_2.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > image_trial_2.tStartRefresh + 0.1-frameTolerance:
                        # keep track of stop time/frame for later
                        image_trial_2.tStop = t  # not accounting for scr refresh
                        image_trial_2.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'image_trial_2.stopped')
                        image_trial_2.setAutoDraw(False)
                # *image_trial_p_port_2* updates
                if image_trial_p_port_2.status == NOT_STARTED and tThisFlip >= 0.1-frameTolerance:
                    # keep track of start time/frame for later
                    image_trial_p_port_2.frameNStart = frameN  # exact frame index
                    image_trial_p_port_2.tStart = t  # local t and not account for scr refresh
                    image_trial_p_port_2.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(image_trial_p_port_2, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'image_trial_p_port_2.started')
                    image_trial_p_port_2.status = STARTED
                    win.callOnFlip(image_trial_p_port_2.setData, int(condition))
                if image_trial_p_port_2.status == STARTED:
                    if frameN >= (image_trial_p_port_2.frameNStart + 1):
                        # keep track of stop time/frame for later
                        image_trial_p_port_2.tStop = t  # not accounting for scr refresh
                        image_trial_p_port_2.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'image_trial_p_port_2.stopped')
                        image_trial_p_port_2.status = FINISHED
                        win.callOnFlip(image_trial_p_port_2.setData, int())
                
                # check for quit (typically the Esc key)
                if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
                    core.quit()
                
                # check if all components have finished
                if not continueRoutine:  # a component has requested a forced-end of Routine
                    routineForceEnded = True
                    break
                continueRoutine = False  # will revert to True if at least one component still running
                for thisComponent in not_displayed_trialComponents:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "not_displayed_trial" ---
            for thisComponent in not_displayed_trialComponents:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # Run 'End Routine' code from oddball_trials_2
            trial_number += 1
            
            trials.addData('image_this_trial', image_this_trial)
            trials.addData('trial_type', trial_type)
            trials.addData('accuracy', accuracy)
            trials.addData("condition", condition)
            trials.addData('fixation_colour', fixation_colour)
            trials.addData('beep_volume', beep_volume)
            
            
            if image_trial_p_port_2.status == STARTED:
                win.callOnFlip(image_trial_p_port_2.setData, int())
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if routineForceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-0.200000)
            thisExp.nextEntry()
            
        # completed len(not_displayed) repeats of 'not_displayed_loop'
        
        thisExp.nextEntry()
        
    # completed 5.0 repeats of 'block'
    
    
    # --- Prepare to start Routine "longerBreak" ---
    continueRoutine = True
    routineForceEnded = False
    # update component parameters for each repeat
    endLongBreak.keys = []
    endLongBreak.rt = []
    _endLongBreak_allKeys = []
    # Run 'Begin Routine' code from align_text
    block_number+=1
    
    longerBreakText.alignText = "left"
    
    longerBreakText.text = f"You’re doing great! You may now take a longer break before the next block begins. \n \nYou've completed {block_number} blocks out of 20. \n \nPress the button if you’re ready to start. Otherwise it will start automatically after 90 seconds. \n \nAs usual, the countdown will start 15 seconds before the sequence begins.\n \nGood luck!"
    # keep track of which components have finished
    longerBreakComponents = [longerBreakText, endLongBreak]
    for thisComponent in longerBreakComponents:
        thisComponent.tStart = None
        thisComponent.tStop = None
        thisComponent.tStartRefresh = None
        thisComponent.tStopRefresh = None
        if hasattr(thisComponent, 'status'):
            thisComponent.status = NOT_STARTED
    # reset timers
    t = 0
    _timeToFirstFrame = win.getFutureFlipTime(clock="now")
    frameN = -1
    
    # --- Run Routine "longerBreak" ---
    while continueRoutine and routineTimer.getTime() < 75.0:
        # get current time
        t = routineTimer.getTime()
        tThisFlip = win.getFutureFlipTime(clock=routineTimer)
        tThisFlipGlobal = win.getFutureFlipTime(clock=None)
        frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
        # update/draw components on each frame
        
        # *longerBreakText* updates
        if longerBreakText.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            longerBreakText.frameNStart = frameN  # exact frame index
            longerBreakText.tStart = t  # local t and not account for scr refresh
            longerBreakText.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(longerBreakText, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'longerBreakText.started')
            longerBreakText.setAutoDraw(True)
        if longerBreakText.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > longerBreakText.tStartRefresh + 75-frameTolerance:
                # keep track of stop time/frame for later
                longerBreakText.tStop = t  # not accounting for scr refresh
                longerBreakText.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'longerBreakText.stopped')
                longerBreakText.setAutoDraw(False)
        
        # *endLongBreak* updates
        waitOnFlip = False
        if endLongBreak.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
            # keep track of start time/frame for later
            endLongBreak.frameNStart = frameN  # exact frame index
            endLongBreak.tStart = t  # local t and not account for scr refresh
            endLongBreak.tStartRefresh = tThisFlipGlobal  # on global time
            win.timeOnFlip(endLongBreak, 'tStartRefresh')  # time at next scr refresh
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'endLongBreak.started')
            endLongBreak.status = STARTED
            # keyboard checking is just starting
            waitOnFlip = True
            win.callOnFlip(endLongBreak.clock.reset)  # t=0 on next screen flip
            win.callOnFlip(endLongBreak.clearEvents, eventType='keyboard')  # clear events on next screen flip
        if endLongBreak.status == STARTED:
            # is it time to stop? (based on global clock, using actual start)
            if tThisFlipGlobal > endLongBreak.tStartRefresh + 75-frameTolerance:
                # keep track of stop time/frame for later
                endLongBreak.tStop = t  # not accounting for scr refresh
                endLongBreak.frameNStop = frameN  # exact frame index
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'endLongBreak.stopped')
                endLongBreak.status = FINISHED
        if endLongBreak.status == STARTED and not waitOnFlip:
            theseKeys = endLongBreak.getKeys(keyList=['space'], waitRelease=False)
            _endLongBreak_allKeys.extend(theseKeys)
            if len(_endLongBreak_allKeys):
                endLongBreak.keys = _endLongBreak_allKeys[-1].name  # just the last key pressed
                endLongBreak.rt = _endLongBreak_allKeys[-1].rt
                # a response ends the routine
                continueRoutine = False
        
        # check for quit (typically the Esc key)
        if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
            core.quit()
        
        # check if all components have finished
        if not continueRoutine:  # a component has requested a forced-end of Routine
            routineForceEnded = True
            break
        continueRoutine = False  # will revert to True if at least one component still running
        for thisComponent in longerBreakComponents:
            if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                continueRoutine = True
                break  # at least one component has not yet finished
        
        # refresh the screen
        if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
            win.flip()
    
    # --- Ending Routine "longerBreak" ---
    for thisComponent in longerBreakComponents:
        if hasattr(thisComponent, "setAutoDraw"):
            thisComponent.setAutoDraw(False)
    # check responses
    if endLongBreak.keys in ['', [], None]:  # No response was made
        endLongBreak.keys = None
    resetSampleList.addData('endLongBreak.keys',endLongBreak.keys)
    if endLongBreak.keys != None:  # we had a response
        resetSampleList.addData('endLongBreak.rt', endLongBreak.rt)
    # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
    if routineForceEnded:
        routineTimer.reset()
    else:
        routineTimer.addTime(-75.000000)
    thisExp.nextEntry()
    
# completed 20.0 repeats of 'resetSampleList'


# --- Prepare to start Routine "goodbyeScreen" ---
continueRoutine = True
routineForceEnded = False
# update component parameters for each repeat
endExperiment.keys = []
endExperiment.rt = []
_endExperiment_allKeys = []
# keep track of which components have finished
goodbyeScreenComponents = [end_text, endExperiment]
for thisComponent in goodbyeScreenComponents:
    thisComponent.tStart = None
    thisComponent.tStop = None
    thisComponent.tStartRefresh = None
    thisComponent.tStopRefresh = None
    if hasattr(thisComponent, 'status'):
        thisComponent.status = NOT_STARTED
# reset timers
t = 0
_timeToFirstFrame = win.getFutureFlipTime(clock="now")
frameN = -1

# --- Run Routine "goodbyeScreen" ---
while continueRoutine and routineTimer.getTime() < 30.0:
    # get current time
    t = routineTimer.getTime()
    tThisFlip = win.getFutureFlipTime(clock=routineTimer)
    tThisFlipGlobal = win.getFutureFlipTime(clock=None)
    frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
    # update/draw components on each frame
    
    # *end_text* updates
    if end_text.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
        # keep track of start time/frame for later
        end_text.frameNStart = frameN  # exact frame index
        end_text.tStart = t  # local t and not account for scr refresh
        end_text.tStartRefresh = tThisFlipGlobal  # on global time
        win.timeOnFlip(end_text, 'tStartRefresh')  # time at next scr refresh
        # add timestamp to datafile
        thisExp.timestampOnFlip(win, 'end_text.started')
        end_text.setAutoDraw(True)
    if end_text.status == STARTED:
        # is it time to stop? (based on global clock, using actual start)
        if tThisFlipGlobal > end_text.tStartRefresh + 30-frameTolerance:
            # keep track of stop time/frame for later
            end_text.tStop = t  # not accounting for scr refresh
            end_text.frameNStop = frameN  # exact frame index
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'end_text.stopped')
            end_text.setAutoDraw(False)
    
    # *endExperiment* updates
    waitOnFlip = False
    if endExperiment.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
        # keep track of start time/frame for later
        endExperiment.frameNStart = frameN  # exact frame index
        endExperiment.tStart = t  # local t and not account for scr refresh
        endExperiment.tStartRefresh = tThisFlipGlobal  # on global time
        win.timeOnFlip(endExperiment, 'tStartRefresh')  # time at next scr refresh
        # add timestamp to datafile
        thisExp.timestampOnFlip(win, 'endExperiment.started')
        endExperiment.status = STARTED
        # keyboard checking is just starting
        waitOnFlip = True
        win.callOnFlip(endExperiment.clock.reset)  # t=0 on next screen flip
        win.callOnFlip(endExperiment.clearEvents, eventType='keyboard')  # clear events on next screen flip
    if endExperiment.status == STARTED:
        # is it time to stop? (based on global clock, using actual start)
        if tThisFlipGlobal > endExperiment.tStartRefresh + 30-frameTolerance:
            # keep track of stop time/frame for later
            endExperiment.tStop = t  # not accounting for scr refresh
            endExperiment.frameNStop = frameN  # exact frame index
            # add timestamp to datafile
            thisExp.timestampOnFlip(win, 'endExperiment.stopped')
            endExperiment.status = FINISHED
    if endExperiment.status == STARTED and not waitOnFlip:
        theseKeys = endExperiment.getKeys(keyList=['space'], waitRelease=False)
        _endExperiment_allKeys.extend(theseKeys)
        if len(_endExperiment_allKeys):
            endExperiment.keys = _endExperiment_allKeys[-1].name  # just the last key pressed
            endExperiment.rt = _endExperiment_allKeys[-1].rt
            # a response ends the routine
            continueRoutine = False
    
    # check for quit (typically the Esc key)
    if endExpNow or defaultKeyboard.getKeys(keyList=["escape"]):
        core.quit()
    
    # check if all components have finished
    if not continueRoutine:  # a component has requested a forced-end of Routine
        routineForceEnded = True
        break
    continueRoutine = False  # will revert to True if at least one component still running
    for thisComponent in goodbyeScreenComponents:
        if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
            continueRoutine = True
            break  # at least one component has not yet finished
    
    # refresh the screen
    if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
        win.flip()

# --- Ending Routine "goodbyeScreen" ---
for thisComponent in goodbyeScreenComponents:
    if hasattr(thisComponent, "setAutoDraw"):
        thisComponent.setAutoDraw(False)
# check responses
if endExperiment.keys in ['', [], None]:  # No response was made
    endExperiment.keys = None
thisExp.addData('endExperiment.keys',endExperiment.keys)
if endExperiment.keys != None:  # we had a response
    thisExp.addData('endExperiment.rt', endExperiment.rt)
thisExp.nextEntry()
# using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
if routineForceEnded:
    routineTimer.reset()
else:
    routineTimer.addTime(-30.000000)

# --- End experiment ---
# Flip one final time so any remaining win.callOnFlip() 
# and win.timeOnFlip() tasks get executed before quitting
win.flip()

# these shouldn't be strictly necessary (should auto-save)
thisExp.saveAsWideText(filename+'.csv', delim='auto')
thisExp.saveAsPickle(filename)
logging.flush()
# make sure everything is closed down
if eyetracker:
    eyetracker.setConnectionState(False)
thisExp.abort()  # or data files will save again on exit
win.close()
core.quit()
