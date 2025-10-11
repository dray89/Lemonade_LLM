"""
Easy to edit and extend Pydantic classes.
Can serve as a starting point for your own projects!
Demonstrates major Pydantic and pydantic_settings features in 5 classes.

Classes:
1. CommaSeparatedEnvSource - Custom environment variable parsing
2. NestedDataModel - BaseModel for nested configurations
3. AzureKeyVaultConfig - Azure Key Vault secrets integration
4. GoogleCloudSecretsConfig - GCP Secret Manager + Docker secrets
5. ApplicationConfig - Core Pydantic validation features 
"""

from datetime import datetime
import sys
import json
import os
from typing import Union, Any, Optional
from collections.abc import Callable
from pydantic.fields import FieldInfo
import json
from datetime import datetime
from typing import Any, Dict, Optional, Set, Union
try:
    import yaml  # optional dependency for to_yaml
except Exception: 
    yaml = None

from pydantic_config_loader import LoadConfig
from typing_extensions import Annotated
from pydantic import (
    Strict,             # See https://docs.pydantic.dev/latest/concepts/strict_mode/#using-the-strict-metadata-class
    BaseModel,          # Core typed data model with validation and serialization
    ConfigDict,         # v2 model config (assign to `model_config` for env prefix, extra, etc.)
    ValidationError,    # Exception raised on validation failures (.errors() for details)
    Field,              # Field metadata: default, alias, examples, constraints, repr=False
    AliasChoices,       # Allow multiple input aliases for one field when parsing
    AmqpDsn,            # DSN type for AMQP, validates scheme/host/port and dumps as string in JSON
    ImportString,       # Validate and import a dotted path, stores the imported object
    PostgresDsn,        # DSN type for PostgreSQL, validated and JSON-serialized as string
    RedisDsn,           # DSN type for Redis, validated and JSON-serialized as string
    SecretStr,          # Secret string with masked repr and masked JSON dump
    TypeAdapter,        # Validate/serialize arbitrary types without defining a BaseModel
)

from pydantic_settings import (
    BaseSettings,                 # Settings model that can load values from multiple sources (env, files, CLI)
    CliPositionalArg,             # Mark a settings field as a positional CLI argument
    CliSubCommand,                # Define a subcommand with its own settings model
    get_subcommand,               # Helper to read which subcommand was chosen from CLI args
    EnvSettingsSource,            # Built-in source that reads environment variables (supports nested delimiters)
    PydanticBaseSettingsSource,   # Base class to implement a custom settings source
    SettingsConfigDict,           # v2 settings config dict (env_prefix, env_nested_delimiter, case_sensitive, etc.)
    CliApp,                       # Build a CLI app from your settings models with flags and help text
    AzureKeyVaultSettingsSource,          # Cloud secret source for Azure Key Vault (requires extra deps)
    GoogleSecretManagerSettingsSource,    # Cloud secret source for Google Secret Manager (requires extra deps)
)


# =============================================================================
# CLASS 1: Custom Environment Source
# =============================================================================

class CommaSeparatedEnvSource(EnvSettingsSource):
    """
    Custom env source to parse comma-separated strings into lists.

    Example: `WORKER_IDS=1,2,3` becomes `[1, 2, 3]`.
    """

    def prepare_field_value(
        self, field_name: str, field: FieldInfo, value: Any, value_is_complex: bool
    ) -> Any:
        """Parse comma-separated values for 'worker_ids' and JSON for others."""
        if field_name == 'worker_ids':
            return [int(x.strip()) for x in value.split(',')]
        if isinstance(value, (str, bytes, bytearray)):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value


# =============================================================================
# CLASS 5: Application Configuration (Core Features + CLI)
# =============================================================================

class CLICommand(BaseModel):
    """
    CLI subcommand for git-like operations.

    Usage:
        python app.py clone <repository> <directory> --branch=main --depth=1
    """
    repository: CliPositionalArg[str]
    directory: CliPositionalArg[str]
    branch: str = Field(default='main', alias='branch-name')
    depth: int = Field(default=1, alias='clone-depth')

    async def cli_cmd(self) -> None:
        """Execute async git clone operation."""
        print(f'Cloning from "{self.repository}" into "{self.directory}" (branch: {self.branch}, depth: {self.depth})')


class ApplicationConfig(BaseSettings):
    """
    Core application configuration demonstrating most Pydantic features.

    Demonstrates:
    - Type validation (str, int, float, datetime, list, set)
    - DSN validation (Redis, PostgreSQL, AMQP)
    - Field aliases (alias, validation_alias, AliasChoices)
    - ImportString for dynamic function imports
    - Environment variable prefix
    - Nested delimiter for complex objects
    - Case sensitivity
    - String max length validation
    - Revalidate instances on assignment
    - Nested models (DatabaseCredentials, RedisConfig, NestedDataModel)
    - CLI parsing with CliSubCommand
    - SecretStr for sensitive data


    """

    # =========================================================================
    # Basic Type Validation
    # =========================================================================
    user_id: int
    username: str = 'admin'
    signup_timestamp: datetime | None = None
    max_workers: int = 4
    request_timeout: float = 30.5
    batch_size: int = 100
    retry_count: int = 3

    # =========================================================================
    # Collections
    # =========================================================================
    worker_ids: list[int] = []
    batch_sizes: list[int] = []
    allowed_domains: set[str] = set()

    # =========================================================================
    # Authentication & Security (with aliases)
    # =========================================================================
    auth_token: str = Field(default='default-token', validation_alias='my_auth_key')
    api_key: str = Field(default='default-key', alias='my_api_key')

    # =========================================================================
    # Database Connection Strings (DSN validation)
    # =========================================================================
    redis_dsn: RedisDsn = Field(
        default='redis://user:pass@localhost:6379/1',
        validation_alias=AliasChoices('service_redis_dsn', 'redis_url'),
    )
    postgres_dsn: PostgresDsn = 'postgres://user:pass@localhost:5432/app_db'
    message_queue_dsn: AmqpDsn = 'amqp://user:pass@localhost:5672/'

    # =========================================================================
    # Dynamic Import (ImportString)
    # =========================================================================
    data_transform_function: ImportString[Callable[[Any], Any]] = 'math.ceil'

    # =========================================================================
    # Nested Models
    # =========================================================================
    database: DatabaseCredentials = DatabaseCredentials(
        username='app_user',
        password=SecretStr('changeme'), # Put in your own value
    )
    redis_cache: RedisConfig = RedisConfig()
    nested_data: NestedDataModel = NestedDataModel(
        project_name='default-project',
        database=DatabaseCredentials(
            username='nested_user',
            password=SecretStr('nested_pass'),
        ),
        redis=RedisConfig(),
    )

    # =========================================================================
    # Model Configuration
    # =========================================================================
    model_config = SettingsConfigDict(
        env_prefix='APP_',
        env_nested_delimiter='__',
        case_sensitive=True,
        str_max_length=500,
        revalidate_instances='always',
        populate_by_name=True,  # Allow both field names and aliases
    )

