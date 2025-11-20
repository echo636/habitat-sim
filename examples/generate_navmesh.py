import habitat_sim
import os
import numpy as np
import trimesh


original_ply = "/home/echo/Downloads/scene0000_00_vh_clean_2.ply"
rotated_ply = original_ply.replace(".ply", "_y_up.ply")
output_navmesh = rotated_ply.replace(".ply", ".navmesh")


def step1_rotate_mesh():
    print(f"正在加载并旋转网格: {original_ply}")
    
    if not os.path.exists(original_ply):
        print(f"错误：找不到原始文件 {original_ply}")
        return False

    mesh = trimesh.load(original_ply, process=False)

    # 让 +Z 映射到 +Y
    transform_matrix = np.array([
        [1.0,  0.0,  0.0, 0.0],
        [0.0,  0.0,  1.0, 0.0], 
        [0.0, -1.0,  0.0, 0.0], 
        [0.0,  0.0,  0.0, 1.0]
    ])

    mesh.apply_transform(transform_matrix)

    print(f"正在保存旋转后的 Mesh 至: {rotated_ply} ...")
    mesh.export(rotated_ply)
    print("Mesh 旋转完成！")
    return True

def step2_generate_navmesh():
    print(f"正在基于旋转后的 Mesh 计算 NavMesh...")
    
    backend_cfg = habitat_sim.SimulatorConfiguration()
    backend_cfg.scene_id = rotated_ply 
    
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])

    try:
        sim = habitat_sim.Simulator(cfg)
    except Exception as e:
        print(f"错误：Simulator 初始化失败: {e}")
        return

    navmesh_settings = habitat_sim.NavMeshSettings()
    navmesh_settings.set_defaults()
    navmesh_settings.agent_radius = 0.1
    navmesh_settings.agent_height = 1.5
    navmesh_settings.agent_max_climb = 0.2
    
    navmesh_settings.agent_max_slope = 45 

    print("正在运行 Recast 算法...")
    success = sim.recompute_navmesh(sim.pathfinder, navmesh_settings)

    if success:
        sim.pathfinder.save_nav_mesh(output_navmesh)
        print(f"成功！NavMesh 已保存至: {output_navmesh}")
        print(f"可导航面积: {sim.pathfinder.navigable_area:.2f} m²")
    else:
        print("NavMesh 计算失败！")

    sim.close()

def main():
    if step1_rotate_mesh():
        step2_generate_navmesh()
        print("\n预处理完成！")

if __name__ == "__main__":
    main()