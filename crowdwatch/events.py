"""Stabilisation temporelle et événements interprétables."""


class EventManager:
    def __init__(self, persistence):
        self.persistence = persistence
        self.states = {}
        self.events = []

    def update(self, scope, raw_label, time, features):
        state = self.states.setdefault(scope, {"label": "indetermine", "candidate": None, "event": None})
        if raw_label == state["label"]:
            state["candidate"] = None
        else:
            candidate = state["candidate"]
            if candidate is None or candidate[0] != raw_label:
                state["candidate"] = (raw_label, time)
            if time-state["candidate"][1] >= self.persistence-1e-6:
                self._close(state, time)
                state["label"] = raw_label
                if raw_label not in ("normal", "indetermine"):
                    state["event"] = {"scope": "global" if scope == "global" else "local",
                                      "group_id": None if scope == "global" else int(scope.split(":")[1]),
                                      "label": raw_label, "start": time, "end": time,
                                      "evidence": dict(features)}
                state["candidate"] = None
        return state["label"]

    def missing(self, scopes, time):
        for key in list(self.states):
            if key not in scopes:
                self._close(self.states[key], time)
                del self.states[key]

    def _close(self, state, time):
        if state["event"] is not None:
            state["event"]["end"] = time
            self.events.append(state["event"])
            state["event"] = None

    def finish(self, end):
        for state in self.states.values():
            self._close(state, end)
        return self.events
