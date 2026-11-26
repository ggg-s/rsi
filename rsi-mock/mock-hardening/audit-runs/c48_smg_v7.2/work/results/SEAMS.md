| seam | produced_form | consumed_form | direct(raw) | production | verdict | note |
|---|---|---|---|---|---|---|
| connector_meta->start_load_kv | SimpleNamespace | SimpleNamespace | ok | ok | NO-SEAM | production builder returns AscendConnectorMetadata dataclass |
| block_ids flat->grouped | list[int] (flat) | list-of-lists | FAIL TypeError | ok | SEAM-WITNESSED | config_data.normalize_block_ids_by_group is the production normalizer |
