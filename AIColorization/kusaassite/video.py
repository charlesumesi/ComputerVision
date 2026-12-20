from pathlib import Path
import os
import shutil
import time
import cv2 as cv
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import model_from_json
from moviepy.editor import *


NN_COLORIZATION_PATH = "kusaassite/colorization"
C_SAVE_PATH = 'kusaassite/static/images/colorization'
#C_SAVE_PATH = "/var/www/tricolvid.org/static/images/colorization"

class TVideo(object):

    """Class for film colorization"""

    def __init__(self, title_f, start, end, session_id):

        # Define arguments for class
        self.session_id = session_id
        self.title_f = title_f
        self.start = start
        self.end = end

        # Sort out required directories
        self.title_path = C_SAVE_PATH + '/' + str(self.title_f) + '.mp4'
        Path(C_SAVE_PATH + '/' + str(self.session_id)).mkdir(exist_ok=True)
        self.dir = C_SAVE_PATH + '/' + str(self.session_id) + '/'
        Path(self.dir + 'test_frames').mkdir(exist_ok=True)
        Path(self.dir + 'colorized_frames').mkdir(exist_ok=True)

        # Define variables for Celery progress bar
        self.subclip_destination, self.total_subclip_frames = TVideo.get_celery_variable(self)  # Also excutes a number of key functions
        self.count = 0

        # Define variables for colorized frames that will be assembled
        self.video = cv.VideoCapture(self.subclip_destination)
        self.width = self.video.get(cv.CAP_PROP_FRAME_WIDTH)   # 3
        self.height = self.video.get(cv.CAP_PROP_FRAME_HEIGHT)  # 4
        self.fps = self.video.get(cv.CAP_PROP_FPS)

        # Define the codec and create VideoWriter object for the frames that will assembled
        self.codec = cv.VideoWriter_fourcc(*"mp4v")
        self.colorized_destination = self.dir + str(self.session_id) +  '_colorized' + '.mp4'
        self.out = cv.VideoWriter(self.colorized_destination, self.codec, self.fps, (int(self.width), int(self.height)))

        # Get trained neural network
        self.json_file = open(NN_COLORIZATION_PATH + '/' + 'pefc_trained_net_gen2.json', 'r')
        self.loaded_model_json = self.json_file.read()
        self.json_file.close()
        self.loaded_model = model_from_json(self.loaded_model_json)
        self.loaded_model.load_weights(NN_COLORIZATION_PATH + '/' + 'pefc_trained_net_genModel2.weights.h5')
        self.loaded_model.compile(loss='binary_crossentropy', optimizer='rmsprop', metrics=['accuracy'])

    def remove_old_dir(self):

        """Removes folders older than two days"""

        # Remove folders older than two days (but not free-standing files!)
        now = time.time()  # Time in seconds since the beginning of the epoch
        for folder in os.listdir(C_SAVE_PATH):
            folder_path = os.path.join(C_SAVE_PATH + '/', folder)
            if os.stat(folder_path).st_mtime < now - 2 * 86400 and os.path.isdir(folder_path):   # os.stat()st_mtime returns the time in seconds since the beginning of the epoch of the most recent modification of the folder or file 
                shutil.rmtree(folder_path)
            else:
                pass

    def clear_oldwork_fromcurrent(self):

        """Removes old work from required folder for current job if it already exists"""
        """If the required folder already exists, it would be less than two days old"""

        subdir_list = ['test_frames', 'colorized_frames']
        for subdir in subdir_list:
            if Path(self.dir + subdir).exists():
                for f in os.listdir(self.dir + subdir):
                    f_path = os.path.join(self.dir + subdir, f)
                    if os.path.isfile(f_path) or os.path.islink(f_path):
                        os.remove(f_path)
                    elif os.path.isdir(f_path):
                        shutil.rmtree(f_path)
    
    def check_start_and_end(self):

        """Checks validity of start and end times and limits duration of requested subclip from video"""

        clip = VideoFileClip(self.title_path)  
        duration = clip.duration 

        try:
            start = float(self.start)
            end = float(self.end)
            subclip_duration = float(end) - float(start) # Duration of requested subclip from video

            if start >= float(duration) or end > float(duration) or subclip_duration > 20.0:
                return 0.0, 1.0, 'outside'  # Defaults if requested start or end times are outside video limits or requested duration exceeds 120s
            else:
                return start, end, 'valid'
        except:
            return 0.0, 1.0, 'invalid' # Defaults if requested start or end times contain invalid characters    
    
    def get_subclip(self):

        """Gets requested subclip from video, and executes previous three functions"""

        # Execute first three functions
        TVideo.remove_old_dir(self)
        TVideo.clear_oldwork_fromcurrent(self)
        start, end, _ = TVideo.check_start_and_end(self)

        # Get subclip
        clip = VideoFileClip(self.title_path)
        subclip = clip.subclip(start, end)  # Requested subclip from video
        subclip_destination = self.dir + str(self.session_id) + '_subclip' + '.mp4'
        subclip.write_videofile(subclip_destination)

        return subclip_destination
    
    def get_celery_variable(self):

        """Gets variable for Celery progress bar and executes the get_subclip() function"""

        subclip_destination = TVideo.get_subclip(self)
        subclip_recall_cap = cv.VideoCapture(subclip_destination)
        total_subclip_frames = subclip_recall_cap.get(cv.CAP_PROP_FRAME_COUNT)

        return subclip_destination, total_subclip_frames
    
    def colorize_subclip(self):

        """Colorizes requested subclip (note that audio is lost in the process)"""

        SIZE = 256  # size the images were resized before training colorizing neural network

        while self.count < int(self.total_subclip_frames):

            _, frame = self.video.read()
            frame_destination = self.dir + "test_frames/frame%d.png" % self.count
            cv.imwrite(frame_destination, frame)   # Saving the frames as image files before colorizing appears to produce better results than colorizing the frame directly
            frame_recalled = cv.imread(frame_destination)

            gray_single = cv.cvtColor(frame_recalled, cv.COLOR_BGR2RGB)
            gray_single2 = cv.resize(gray_single, (SIZE, SIZE))
            gray_single3 = gray_single2.astype('float32') / 255.0
            gray_single4 = gray_single3.reshape(1, SIZE, SIZE, 3)

            single_prediction = self.loaded_model(gray_single4, training=True) # Which is better: training=False (default) or training=True?
            single_prediction2 = single_prediction.numpy()
            single_prediction3 = 255 * single_prediction2 # Important step if saving the image
            single_prediction4 = single_prediction3.reshape(SIZE, SIZE, 3)
            single_prediction5 = cv.resize(single_prediction4, (frame.shape[1], frame.shape[0]))

            single_prediction6 = cv.cvtColor(single_prediction5, cv.COLOR_RGB2BGR) # Important step if saving using OpenCV
            prediction_destination = self.dir + "colorized_frames/frame%d.png" % self.count
            cv.imwrite(prediction_destination, single_prediction6)

            prediction_recalled = cv.imread(prediction_destination)
            self.out.write(prediction_recalled)
            yield self.count
            self.count += 1

            if self.count == int(self.total_subclip_frames):
                break

        self.video.release()
        self.out.release()