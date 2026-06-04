try:
    from ._version import __version__
except ImportError:
    # Fallback when using the package in dev mode without installing
    # in editable mode with pip. It is highly recommended to install
    # the package from a stable release or in editable mode: https://pip.pypa.io/en/stable/topics/local-project-installs/#editable-installs
    import warnings
    warnings.warn("Importing 'jupyter_ai_persona_manager' outside a proper installation.")
    __version__ = "dev"

# Backward compatibility
from jupyter_mcp_manager import McpSettings, McpServerHttp, McpServerStdio

from .base_persona import BasePersona, PersonaDefaults, PreparationState
from .auth_manager import PersonaAuthManager, PersonaAuthSpec, PersonaNotAuthenticated
from .doc_markers import (
    ContractLevel,
    get_contract_level,
    mark_consumer_api,
    mark_optional,
    mark_recommended,
    mark_required,
    mark_subclass_api,
)
from .persona_manager import PersonaManager, PersonaRequirementsUnmet
from .persona_events import (
    PersonaManagerSessionState,
    PersonaSessionState,
    register_persona_event_schemas,
)
from .awareness_models import (
    CommandOption,
    ModelConfiguration,
    ModelOption,
    ModelSpec,
    PersonaOption,
    SettingConfiguration,
    SettingOption,
    Usage,
)
from .extension import PersonaManagerExtension


def _jupyter_labextension_paths():
    return [{
        "src": "labextension",
        "dest": "@jupyter-ai/persona-manager"
    }]


def _jupyter_server_extension_points():
    return [{"module": "jupyter_ai_persona_manager", "app": PersonaManagerExtension}]
