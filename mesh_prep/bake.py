import bpy


def emission_copy(material):
    tree = material.node_tree
    output = tree.get_output_node("CYCLES") if tree else None
    if not output or not output.inputs["Surface"].is_linked:
        raise ValueError(f"{material.name} has no connected material output")
    shader = output.inputs["Surface"].links[0].from_node
    if shader.type != "BSDF_PRINCIPLED":
        raise ValueError(f"{material.name} needs a Principled BSDF connected directly to Surface")
    color = shader.inputs["Base Color"]
    emit = tree.nodes.new("ShaderNodeEmission")
    if color.is_linked:
        tree.links.new(color.links[0].from_socket,emit.inputs["Color"])
    else:
        emit.inputs["Color"].default_value = color.default_value
    tree.links.new(emit.outputs[0],output.inputs["Surface"])
    return [s.name for s in shader.inputs if s != color and s.is_linked]


def transfer(ctx, source, target, p):
    # Keep render settings, selection and source material graphs isolated.
    scene = bpy.data.scenes.new("Mesh Prep bake")
    copies,materials = [],[]
    image = result = None
    committed = False
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        for original in (source,target):
            obj = bpy.data.objects.new("Bake",original.data.copy())
            copies.append(obj)
            scene.collection.objects.link(obj)
            obj.matrix_world = original.matrix_world
        high,low = copies
        omitted = set()
        for i,mat in enumerate(high.data.materials):
            if not mat:
                raise ValueError("Empty source material slot")
            copy = mat.copy()
            materials.append(copy)
            high.data.materials[i] = copy
            omitted.update(emission_copy(copy))
        low.data.materials.clear()
        low.data.uv_layers.active.active_render = True
        result = bpy.data.materials.new(target.name+" Base Color")
        result.use_nodes = True
        low.data.materials.append(result)
        tree = result.node_tree
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.location = (-550,300)
        image = bpy.data.images.new(result.name,p.bake_size,p.bake_size,alpha=False)
        tex.image = image
        tree.nodes.active = tex
        layer = scene.view_layers[0]
        layer.update()
        distance = low.dimensions.length*p.bake_distance/100
        layer.objects.active = low
        for obj in copies:
            obj.select_set(True,view_layer=layer)
        with ctx.temp_override(scene=scene,view_layer=layer,active_object=low,object=low,
                               selected_objects=copies,selected_editable_objects=copies):
            status = bpy.ops.object.bake(type="EMIT",use_selected_to_active=True,
                cage_extrusion=distance,max_ray_distance=2*distance,
                margin=max(1,min(16,int(p.bake_size*p.margin/2))),margin_type="EXTEND")
        if "FINISHED" not in status:
            raise RuntimeError("Cycles cancelled the color bake")
        shader = next(n for n in tree.nodes if n.type=="BSDF_PRINCIPLED")
        tree.links.new(tex.outputs["Color"],shader.inputs["Base Color"])
        image.pack()
        target.data.uv_layers.active.active_render = True
        target.data.materials.clear()
        target.data.materials.append(result)
        committed = True
        return dict(image=image.name,material=result.name,size=p.bake_size,omitted=sorted(omitted))
    finally:
        for obj in copies:
            mesh = obj.data
            bpy.data.objects.remove(obj,do_unlink=True)
            bpy.data.meshes.remove(mesh)
        bpy.data.scenes.remove(scene)
        for mat in materials:
            bpy.data.materials.remove(mat)
        if not committed:
            if result:
                bpy.data.materials.remove(result)
            if image:
                bpy.data.images.remove(image)
