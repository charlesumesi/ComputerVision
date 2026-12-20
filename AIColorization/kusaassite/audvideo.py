from moviepy import *

A_SAVE_PATH = 'kusaassite/static/images/colorization'

class AudVideo(object):

    """Integrates audio with video"""
    
    def __init__(self, session_id):
        self.session_id = session_id
    
    def integrate_aud(self):
        # Recall subclip file with audio (subclip A)
        subclip_recall = A_SAVE_PATH + '/' + str(self.session_id) + '/' + str(self.session_id) + '_subclip.mp4'
        # Get subclip without audio (subclip B)
        out_location = A_SAVE_PATH + '/' + str(self.session_id) + '/' + str(self.session_id) + '_colorized.mp4'
        out_recall = VideoFileClip(out_location)
        try:
            # Extract audio from subclip A
            subclip_audio = AudioFileClip(subclip_recall)
            # Integrate subclip B with audio from subclip A
            out_and_audio = out_recall.with_audio(subclip_audio)
            # Write modified subclip B into a new video file
            final = A_SAVE_PATH + '/' + str(self.session_id) + '/' + str(self.session_id) + '_colorized_with_aud' + '.mp4'
            out_and_audio.write_videofile(final)
            return final, 'with_audio'
        except:
            return out_location, 'no_audio'
