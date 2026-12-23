"""Test configuration.

The parity tests assert that native cases run natively and fallback cases
fall back, which they observe through NativeFallbackWarning, so the warning
is switched on for the whole suite.
"""

import vectorizerkit

vectorizerkit.set_fallback_warnings(True)
