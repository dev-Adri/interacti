import os
import tempfile

os.environ["QT_QPA_PLATFORM"] = "offscreen"      # tests never open a visible window
_home = tempfile.mkdtemp(prefix="interacti-tests-")
for _name in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"):    # nor touch the user's settings or recovery files
    os.environ[_name] = _home
