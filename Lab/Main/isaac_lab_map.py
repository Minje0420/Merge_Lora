import math
from isaaclab.envs import ManagerBasedRLEnvCfg 
from isaaclab.scene import InteractiveSceneCfg 
from isaaclab.utils import configclass 
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, AssetBaseCfg 
from isaaclab.sensors import CameraCfg 

from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg 
from isaaclab.sim.schemas.schemas_cfg import CollisionPropertiesCfg 

import isaaclab.sim as sim_utils 
from isaaclab.actuators import ImplicitActuatorCfg 

# =========================================================================
# ⚙️ [글로벌 환경 설정 변수] 
# 이제 여기서만 숫자를 바꾸면 아래의 모든 코드에 자동으로 적용됩니다!
# =========================================================================
GLOBAL_NUM_ENVS = 1        # 생성할 로봇(환경)의 총 개수
GLOBAL_ENV_SPACING = 15.0   # 로봇과 로봇 사이의 간격 (미터 단위)
# =========================================================================

urdf_spawn_cfg = sim_utils.UrdfFileCfg(
    asset_path="/home/kimminje/Merge_Lora/Lab/so101/so_arm101.urdf", 
    make_instanceable=True, 
    fix_base=True, 
)
urdf_spawn_cfg.joint_drive.gains.stiffness = 20.0 # 파이불릿과 동일한 부드러운 관절 힘(20.0)
urdf_spawn_cfg.joint_drive.gains.damping = 2.0 

@configclass  
class SO101PickAndPlaceSceneCfg(InteractiveSceneCfg): 
    num_envs = GLOBAL_NUM_ENVS      
    env_spacing = GLOBAL_ENV_SPACING 

    light = AssetBaseCfg(
        prim_path="/World/light", 
        spawn=sim_utils.DomeLightCfg(intensity=1000.0, color=(0.5, 0.8, 1.0)), # 조명 색상을 연파랑(하늘색)으로 변경하여 배경 구분
    )  
    
    ground = AssetBaseCfg(
            prim_path="/World/ground", 
            spawn=sim_utils.GroundPlaneCfg(color=(0.647, 0.165, 0.165)), # 현실적인 나무 책상(갈색)색상으로 변경
    )

    
    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",  
        spawn=urdf_spawn_cfg, 
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), 
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=20.0,  # 파이불릿과 동일한 부드러운 관절 힘(20.0)
                damping=2.0,
            ),
        },
    )

    cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.10, 0.025, 0.04), # 2cm짜리 앙증맞은 큐브로 다시 원복!
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=2.0,  # 파이불릿 대비 약 2배 수준의 마찰력
                dynamic_friction=2.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05), # 파이불릿과 물리 동기화 (50g)
            rigid_props=RigidBodyPropertiesCfg(),
            collision_props=CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.25, 0.2, 0.10) # 탁자 위 높이에 맞춤
        ), 
    )

    green_table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/GreenTable",
        spawn=sim_utils.CuboidCfg(
            size=(0.12, 0.12, 0.02), # 얇은 상자(탁자)
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True), # 안 움직이는 고정 탁자
            collision_props=CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.25, 0.2, 0.025)
        ), 
    )

    blue_table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/BlueTable",
        spawn=sim_utils.CuboidCfg(
            size=(0.12, 0.12, 0.02),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
            rigid_props=RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=CollisionPropertiesCfg(),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.25, -0.2, 0.025)
        ), 
    )

    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        update_period=0.01,
        height=480,
        width=480,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(),
        offset=CameraCfg.OffsetCfg(
            pos=(-0.5, -0.25, 0.25),     
            rot=(0.574, -0.628, 0.388, -0.355)
        ), 
    )

    camera_side = CameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraSide",
        update_period=0.01,
        height=480,
        width=480,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(),
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.6, 0.3),  # (변경됨) 로봇 기준 '왼쪽' 측면
            rot=(0.1057, -0.1652, 0.8260, -0.5285) # 왼쪽에서 탁자 중앙을 내려다보는 각도
        ), 
    )

    camera_top = CameraCfg(
        prim_path="{ENV_REGEX_NS}/CameraTop",
        update_period=0.01,
        height=480,
        width=480,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(),
        offset=CameraCfg.OffsetCfg(
            pos=(0.25, 0.0, 0.8),  # 탁자 중앙 바로 위
            rot=(0.0, 0.7071, -0.7071, 0.0) # 화면을 180도 회전하여 조종 방향과 시선을 일치시킴
        ), 
    )



@configclass
class SO101PickAndPlaceEnvCfg(ManagerBasedRLEnvCfg):  
    scene: SO101PickAndPlaceSceneCfg = SO101PickAndPlaceSceneCfg(
        num_envs=GLOBAL_NUM_ENVS,
        env_spacing=GLOBAL_ENV_SPACING
    ) 
    
    def __post_init__(self):
        pass
