#!/usr/bin/env python
"""
ROS里程计发布节点
功能：模拟无人机沿X轴匀速飞行，发布位姿信息到/sim/odom话题
"""

import rospy
from nav_msgs.msg import Odometry                    # 里程计消息类型
from geometry_msgs.msg import Point, Quaternion      # 位置和姿态消息类型
import tf                                            # 坐标变换工具库


def publish():
    """主发布函数：初始化节点并循环发布里程计数据"""
    
    # ========== 初始化ROS节点 ==========
    rospy.init_node('odom_publisher', anonymous=True)
    odom_pub = rospy.Publisher('/sim/odom', Odometry, queue_size=10)  # 创建发布者
    rate = rospy.Rate(30)  # 发布频率30Hz

    # ========== 初始化里程计消息 ==========
    odom_msg = Odometry()
    odom_msg.header.frame_id = "world"      # 参考坐标系：世界坐标系
    odom_msg.child_frame_id = "base_link"   # 子坐标系：机体坐标系

    # ========== 初始状态设置 ==========
    x_position = 0.0      # 初始X位置 (m)
    y_position = 10.0     # 初始Y位置 (m)
    z_position = 1.6      # 飞行高度 (m)
    velocity = 2.0        # 飞行速度 (m/s)

    roll = 0.0            # 横滚角 (rad)
    pitch = 0.0           # 俯仰角 (rad)
    yaw = 0.0             # 偏航角 (rad)

    start_time = rospy.Time.now()  # 记录起始时间

    # ========== 主循环：模拟匀速直线飞行 ==========
    while not rospy.is_shutdown():
        current_time = rospy.Time.now()
        elapsed_time = (current_time - start_time).to_sec()  # 计算经过时间
        x_position = velocity * elapsed_time  # 位移公式: x = v * t

        # 更新位置信息
        odom_msg.header.stamp = current_time
        odom_msg.pose.pose.position = Point(x_position, y_position, z_position)
        
        # 欧拉角转四元数
        q = tf.transformations.quaternion_from_euler(roll, pitch, yaw)
        odom_msg.pose.pose.orientation = Quaternion(*q)
        
        # 更新速度信息
        odom_msg.twist.twist.linear.x = velocity   # X方向线速度
        odom_msg.twist.twist.linear.y = 0          # Y方向线速度
        odom_msg.twist.twist.linear.z = 0          # Z方向线速度
        odom_msg.twist.twist.angular.x = 0         # X轴角速度
        odom_msg.twist.twist.angular.y = 0         # Y轴角速度
        odom_msg.twist.twist.angular.z = 0         # Z轴角速度

        # 发布里程计消息
        odom_pub.publish(odom_msg)

        # 按设定频率休眠
        rate.sleep()


if __name__ == '__main__':
    try:
        publish()
    except rospy.ROSInterruptException:
        pass
