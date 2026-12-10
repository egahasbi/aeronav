export function Ros2TopologyTab() {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <section className="panel" aria-labelledby="ros2-graph-heading">
        <div className="panel-header">
          <div>
            <h2 id="ros2-graph-heading" className="panel-title">
              ROS 2 Humble Package Topology (ros2_ws/src/aeronav_ros2)
            </h2>
            <p className="panel-subtitle">
              Exact node graph, DDS QoS profiles, and TF2 transforms implemented in aeronav_ros2.
            </p>
          </div>
          <span className="tag-chip mono is-teal">ament_python | ROS 2 Humble</span>
        </div>

        <div className="ros-diagram-box">
          <svg
            viewBox="0 0 1080 340"
            className="ros-svg"
            role="img"
            aria-label="ROS 2 node and topic graph connecting vio_ekf_node, a_star_planner_node, and px4_offboard_bridge"
          >
            <defs>
              <marker
                id="arrow-teal"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e" />
              </marker>
              <marker
                id="arrow-slate"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
              </marker>
            </defs>

            {/* Sensor Inputs Column */}
            <rect x="14" y="24" width="246" height="58" rx="4" fill="#f1f5f9" stroke="#64748b" />
            <text x="26" y="47" fontSize="12" fontWeight="700" fill="#0f172a" fontFamily="monospace">
              /imu/data
            </text>
            <text x="26" y="67" fontSize="11" fill="#475569">
              sensor_msgs/Imu (Best Effort)
            </text>

            <rect x="14" y="98" width="246" height="58" rx="4" fill="#f1f5f9" stroke="#64748b" />
            <text x="26" y="121" fontSize="12" fontWeight="700" fill="#0f172a" fontFamily="monospace">
              /vio/odom
            </text>
            <text x="26" y="141" fontSize="11" fill="#475569">
              nav_msgs/Odometry (Best Effort)
            </text>

            <rect x="14" y="192" width="246" height="62" rx="4" fill="#fffbeb" stroke="#b45309" />
            <text x="26" y="216" fontSize="12" fontWeight="700" fill="#92400e" fontFamily="monospace">
              /aeronav/occupancy_grid
            </text>
            <text x="26" y="236" fontSize="11" fill="#92400e">
              OccupancyGrid (Reliable+TL)
            </text>

            <rect x="14" y="268" width="246" height="54" rx="4" fill="#f1f5f9" stroke="#64748b" />
            <text x="26" y="291" fontSize="11" fontWeight="700" fill="#0f172a" fontFamily="monospace">
              /fmu/out/vehicle_local_position
            </text>
            <text x="26" y="309" fontSize="11" fill="#475569">
              PX4 uXRCE-DDS (Best Effort)
            </text>

            {/* Node 1: vio_ekf_node */}
            <rect x="316" y="42" width="218" height="106" rx="5" fill="#ffffff" stroke="#0f766e" strokeWidth="2" />
            <rect x="316" y="42" width="218" height="28" rx="4" fill="#0f766e" />
            <text x="328" y="61" fontSize="12.5" fontWeight="700" fill="#ffffff" fontFamily="monospace">
              vio_ekf_node.py
            </text>
            <text x="328" y="90" fontSize="11.5" fill="#0f172a">
              2D EKF [x, y, vx, vy, yaw]
            </text>
            <text x="328" y="109" fontSize="11" fill="#334155">
              Pub: /aeronav/estimated_pose
            </text>
            <text x="328" y="128" fontSize="11" fontWeight="700" fill="#0f766e" fontFamily="monospace">
              TF2: odom -&gt; base_link
            </text>

            {/* Node 2: a_star_planner_node */}
            <rect x="316" y="198" width="218" height="106" rx="5" fill="#ffffff" stroke="#0f766e" strokeWidth="2" />
            <rect x="316" y="198" width="218" height="28" rx="4" fill="#0f766e" />
            <text x="328" y="217" fontSize="12.5" fontWeight="700" fill="#ffffff" fontFamily="monospace">
              a_star_planner_node.py
            </text>
            <text x="328" y="246" fontSize="11.5" fill="#0f172a">
              8-connected A* + disk inflation
            </text>
            <text x="328" y="265" fontSize="11" fill="#334155">
              Sub: /aeronav/goal_pose
            </text>
            <text x="328" y="284" fontSize="11" fontWeight="700" fill="#0f766e" fontFamily="monospace">
              Pub: /aeronav/planned_path
            </text>

            {/* Node 3: px4_offboard_bridge */}
            <rect x="590" y="112" width="222" height="122" rx="5" fill="#ffffff" stroke="#0f172a" strokeWidth="2" />
            <rect x="590" y="112" width="222" height="28" rx="4" fill="#0f172a" />
            <text x="602" y="131" fontSize="12.5" fontWeight="700" fill="#ffffff" fontFamily="monospace">
              px4_offboard_bridge.py
            </text>
            <text x="602" y="160" fontSize="11.5" fill="#0f172a">
              20 Hz Offboard Setpoint Loop
            </text>
            <text x="602" y="179" fontSize="11" fill="#334155">
              Watchdog timeout (0.5 s)
            </text>
            <text x="602" y="198" fontSize="11" fontWeight="700" fill="#b91c1c">
              Failsafe: FAILSAFE_HOVER
            </text>
            <text x="602" y="217" fontSize="10.5" fill="#475569" fontFamily="monospace">
              Pub: /aeronav/offboard_state
            </text>

            {/* PX4 FMU Target */}
            <rect x="850" y="112" width="216" height="122" rx="5" fill="#f0fdfa" stroke="#0f766e" strokeWidth="1.5" />
            <text x="862" y="138" fontSize="12" fontWeight="700" fill="#0f766e">
              PX4 Autopilot (uXRCE-DDS)
            </text>
            <text x="862" y="164" fontSize="10.2" fill="#334155" fontFamily="monospace">
              /fmu/in/offboard_control_mode
            </text>
            <text x="862" y="186" fontSize="10.2" fill="#334155" fontFamily="monospace">
              /fmu/in/trajectory_setpoint
            </text>
            <text x="862" y="208" fontSize="10.2" fill="#334155" fontFamily="monospace">
              /fmu/in/vehicle_command
            </text>

            {/* Edges */}
            <line x1="260" y1="53" x2="314" y2="80" stroke="#475569" strokeWidth="1.6" markerEnd="url(#arrow-slate)" />
            <line x1="260" y1="127" x2="314" y2="112" stroke="#475569" strokeWidth="1.6" markerEnd="url(#arrow-slate)" />
            <line x1="260" y1="223" x2="314" y2="236" stroke="#b45309" strokeWidth="1.6" markerEnd="url(#arrow-slate)" />
            <line x1="260" y1="295" x2="314" y2="276" stroke="#475569" strokeWidth="1.6" markerEnd="url(#arrow-slate)" />

            <line x1="534" y1="95" x2="588" y2="152" stroke="#0f766e" strokeWidth="2" markerEnd="url(#arrow-teal)" />
            <line x1="534" y1="251" x2="588" y2="195" stroke="#0f766e" strokeWidth="2" markerEnd="url(#arrow-teal)" />
            <line x1="812" y1="173" x2="848" y2="173" stroke="#0f766e" strokeWidth="2" markerEnd="url(#arrow-teal)" />
          </svg>
        </div>
      </section>

      {/* PX4 Offboard Failsafe State Machine */}
      <section className="panel" aria-labelledby="fsm-heading">
        <div className="panel-header">
          <div>
            <h2 id="fsm-heading" className="panel-title">
              PX4 Offboard Failsafe State Machine
            </h2>
            <p className="panel-subtitle">
              Implemented in ros2_ws/src/aeronav_ros2/aeronav_ros2/px4_offboard_bridge.py and px4_bridge/mavlink_offboard_sitl.py.
            </p>
          </div>
        </div>

        <div className="ros-diagram-box">
          <svg
            viewBox="0 0 920 140"
            className="ros-svg"
            role="img"
            aria-label="PX4 offboard finite state machine: INIT to PREFLIGHT_STREAM to ARMED_OFFBOARD to FOLLOWING_PATH with timeout transition to FAILSAFE_HOVER"
          >
            <defs>
              <marker
                id="fsm-arrow"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155" />
              </marker>
              <marker
                id="fsm-alert"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="6"
                markerHeight="6"
                orient="auto"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#b91c1c" />
              </marker>
            </defs>

            <rect x="14" y="34" width="120" height="52" rx="4" fill="#f1f5f9" stroke="#475569" strokeWidth="1.5" />
            <text x="74" y="64" fontSize="12" fontWeight="700" textAnchor="middle" fill="#0f172a" fontFamily="monospace">
              INIT
            </text>

            <rect x="174" y="34" width="170" height="52" rx="4" fill="#f0fdfa" stroke="#0f766e" strokeWidth="1.5" />
            <text x="259" y="56" fontSize="11.5" fontWeight="700" textAnchor="middle" fill="#0f766e" fontFamily="monospace">
              PREFLIGHT_STREAM
            </text>
            <text x="259" y="74" fontSize="10.5" textAnchor="middle" fill="#334155">
              20 setpoints @ 20 Hz
            </text>

            <rect x="384" y="34" width="150" height="52" rx="4" fill="#f0fdfa" stroke="#0f766e" strokeWidth="1.5" />
            <text x="459" y="56" fontSize="11.5" fontWeight="700" textAnchor="middle" fill="#0f766e" fontFamily="monospace">
              ARMED_OFFBOARD
            </text>
            <text x="459" y="74" fontSize="10.5" textAnchor="middle" fill="#334155">
              Mode=6 + Arm cmd
            </text>

            <rect x="574" y="34" width="150" height="52" rx="4" fill="#0f766e" stroke="#0f766e" strokeWidth="1.5" />
            <text x="649" y="56" fontSize="11.5" fontWeight="700" textAnchor="middle" fill="#ffffff" fontFamily="monospace">
              FOLLOWING_PATH
            </text>
            <text x="649" y="74" fontSize="10.5" textAnchor="middle" fill="#f0fdfa">
              NED trajectory tracking
            </text>

            <rect x="760" y="34" width="146" height="52" rx="4" fill="#fef2f2" stroke="#b91c1c" strokeWidth="2" />
            <text x="833" y="56" fontSize="11.5" fontWeight="700" textAnchor="middle" fill="#991b1b" fontFamily="monospace">
              FAILSAFE_HOVER
            </text>
            <text x="833" y="74" fontSize="10.5" textAnchor="middle" fill="#991b1b">
              Hold last safe pose
            </text>

            <line x1="134" y1="60" x2="172" y2="60" stroke="#334155" strokeWidth="1.6" markerEnd="url(#fsm-arrow)" />
            <line x1="344" y1="60" x2="382" y2="60" stroke="#334155" strokeWidth="1.6" markerEnd="url(#fsm-arrow)" />
            <line x1="534" y1="60" x2="572" y2="60" stroke="#334155" strokeWidth="1.6" markerEnd="url(#fsm-arrow)" />
            <line x1="724" y1="60" x2="758" y2="60" stroke="#b91c1c" strokeWidth="1.8" markerEnd="url(#fsm-alert)" />

            <text x="741" y="114" fontSize="11" fontWeight="600" textAnchor="middle" fill="#991b1b">
              Triggered on pose timeout (&gt; 0.5 s) or blocked/empty A* path
            </text>
          </svg>
        </div>
      </section>

      {/* Honest Scope Boundary */}
      <section className="panel" aria-labelledby="scope-heading">
        <div className="panel-header">
          <div>
            <h2 id="scope-heading" className="panel-title">
              Deployment Scope Boundary (1 GB VPS vs Local SITL)
            </h2>
            <p className="panel-subtitle">
              Clear separation between what executes live on this CPU container and local ROS 2 / PX4 SITL tooling.
            </p>
          </div>
        </div>

        <div className="scope-grid">
          <div className="state-box">
            <strong>Live in Single 1 GB VPS Container (Docker)</strong>
            <ul className="scope-list">
              <li>Real 8-connected A* planner, Euclidean obstacle inflation, and LOS path smoothing.</li>
              <li>Real 2D EKF sensor fusion (GPS+IMU vs GPS-Denied VIO+IMU + range-bearing loop closure).</li>
              <li>Real pymavlink MAVLink v2 binary frame serialization/deserialization and QGC .plan export.</li>
              <li>Real OpenCV classical contour perception and optional cv2.dnn ONNX inference (zero PyTorch).</li>
            </ul>
          </div>

          <div className="state-box">
            <strong>Local WSL2 / Linux Workstation (docker-compose.ros2.yml)</strong>
            <ul className="scope-list">
              <li>
                Full ROS 2 Humble ament_python workspace (
                <code className="mono">colcon build</code> +{" "}
                <code className="mono">aeronav_sim.launch.py</code>).
              </li>
              <li>PX4 SITL + Gazebo Harmonic / Classic 3D flight physics connected via uXRCE-DDS or UDP 14540.</li>
              <li>
                QGroundControl desktop loading exported{" "}
                <code className="mono">aeronav_mission.plan</code> files over MAVLink v2.
              </li>
              <li>Simulation-only validation: no physical outdoor flight hours are claimed.</li>
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
}
