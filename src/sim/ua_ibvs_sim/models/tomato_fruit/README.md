`model.sdf.template` is NOT a loadable Gazebo model — it has `{{...}}`
placeholders and deliberately carries no `model.config`, so `model://tomato_fruit`
will not resolve and cannot be spawned by accident.

`spawn_fruit_on_plant.py` reads the template, substitutes per-fruit values from
`config/fruit_anchors.yaml` and `config/single_plant.yaml`, and spawns each
instance through `/gazebo/spawn_sdf_model` as `fruit_00`, `fruit_01`, …
