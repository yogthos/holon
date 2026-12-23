"""What a body in ViZDoom senses, over lines of JSON.

Sent as senses: the picture, what the two ears hear, how far the body turned
since the last step, and health. No labels, objects, positions, compass angle,
kills or rewards are among them. The last two are sent apart, under "score",
for whoever judges the play and not for the agent.

Commands: open {scenario, seed, skip, grey}, reset {seed}, step {action}, close.
An action is the index of the one button that is held, or -1 for none.
"""
import json
import os
import sys

import numpy as np
import vizdoom as vd

WIDTH, HEIGHT = 80, 60
SOUND = 1024
VARIABLES = (vd.GameVariable.HEALTH, vd.GameVariable.ANGLE, vd.GameVariable.KILLCOUNT)


class Body:
    def open(self, scenario, seed, skip=4, grey=False):
        game = vd.DoomGame()
        game.load_config(os.path.join(vd.scenarios_path, scenario + ".cfg"))
        game.set_window_visible(False)
        game.set_mode(vd.Mode.PLAYER)
        game.set_screen_resolution(vd.ScreenResolution.RES_160X120)
        game.set_screen_format(vd.ScreenFormat.RGB24)
        game.set_render_hud(False)
        game.set_labels_buffer_enabled(False)
        game.set_objects_info_enabled(False)
        game.set_audio_buffer_enabled(True)
        game.set_audio_sampling_rate(vd.SamplingRate.SR_11025)
        game.set_audio_buffer_size(skip)
        # the sound library stops the whole game in some scenarios otherwise
        game.add_game_args("+snd_efx 0")
        for v in VARIABLES:
            if v not in game.get_available_game_variables():
                game.add_available_game_variable(v)
        game.set_seed(seed)
        game.init()
        self.game, self.skip, self.grey = game, skip, grey
        self.buttons = len(game.get_available_buttons())
        return {"buttons": self.buttons, "width": WIDTH, "height": HEIGHT,
                "channels": 1 if grey else 3, "sample-rate": 11025}

    def picture(self, screen):
        small = screen.reshape(HEIGHT, 2, WIDTH, 2, 3).mean(axis=(1, 3))
        if self.grey:
            small = small @ np.array([0.299, 0.587, 0.114])
        return np.rint(small).astype(np.uint8).tobytes().hex()

    def sense(self, reward, done):
        state = self.game.get_state()
        if state is not None:
            angle = self.game.get_game_variable(vd.GameVariable.ANGLE)
            # Doom counts to the left; to the right is positive here
            turned = 0.0 if self.angle is None else (self.angle - angle + 180.0) % 360.0 - 180.0
            self.angle = angle
            self.kills = self.game.get_game_variable(vd.GameVariable.KILLCOUNT)
            self.senses = {
                "picture": self.picture(state.screen_buffer),
                "sound": state.audio_buffer[-SOUND:].ravel().tolist(),
                "turned": float(np.radians(turned)),
                "health": self.game.get_game_variable(vd.GameVariable.HEALTH)}
        else:
            # nothing is seen or heard after the end, the last moment stands
            self.senses = dict(self.senses, turned=0.0)
            if self.game.is_player_dead():
                self.senses["health"] = 0.0
        return {"senses": self.senses, "done": done, "dead": self.game.is_player_dead(),
                "score": {"kills": self.kills, "reward": reward}}

    def reset(self, seed):
        self.game.set_seed(seed)
        self.game.new_episode()
        self.angle, self.kills = None, 0.0
        return self.sense(0.0, False)

    def step(self, action):
        reward = self.game.make_action([int(i == action) for i in range(self.buttons)], self.skip)
        return self.sense(reward, self.game.is_episode_finished())


def main():
    body = Body()
    for line in sys.stdin:
        message = json.loads(line)
        command = message.pop("cmd")
        if command == "close":
            body.game.close()
            print("{}", flush=True)
            break
        print(json.dumps(getattr(body, command)(**message)), flush=True)


if __name__ == "__main__":
    main()
