from celery import shared_task
from celery_progress.backend import ProgressRecorder
from .models import *
from .video import *
from .audvideo import *

import datetime


@shared_task(bind=True)
def colorize(self, title_f, start, end, session_id):

    """Implements colorization code from video.py"""

    tvideo = TVideo(title_f, start, end, session_id)

    # Variables for Celery progress bar

    progress_recorder = ProgressRecorder(self)
    progress_list = []
    length_list = []

    for i in range(int(tvideo.total_subclip_frames)):
        length_list.append(i)

    begin, finish, validity = tvideo.check_start_and_end()

    # Colorize requested subclip

    if validity == "outside":
        progress_description = '(Chosen times outside film limits; hence, defaulting to time 0 to 1 second...)'
        for _ in range(len(length_list)):
            progress_list.append(next(tvideo.colorize_subclip()))
            progress_recorder.set_progress(len(progress_list), len(length_list), description=progress_description)

    elif validity == "valid":
        progress_description = f'(Processing frames from time {begin} to {finish} seconds...)'
        for _ in range(len(length_list)):
            progress_list.append(next(tvideo.colorize_subclip()))
            progress_recorder.set_progress(len(progress_list), len(length_list), description=progress_description)

    elif validity == "invalid":
        progress_description = '(Chosen times contain invalid character(s); hence, defaulting to time 0 to 1 second...)'
        for _ in range(len(length_list)):
            progress_list.append(next(tvideo.colorize_subclip()))
            progress_recorder.set_progress(len(progress_list), len(length_list), description=progress_description)

    # Record colorized subclip in database
    duration = float(finish) - float(begin)
    save_request = Record(film_colorized = title_f, raw_start = start, raw_end = end,
                          cleaned_start = begin, cleaned_end = finish, duration = duration,
                          session_id = session_id, timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    save_request.save()

