"""Reference policies for sanity checks (not for submission)."""


class NeverDepart:
    def act_many(self, handles, observations, **kw):
        return {h: 0 for h in handles}


class AlwaysForward:
    def act_many(self, handles, observations, **kw):
        return {h: 2 for h in handles}
