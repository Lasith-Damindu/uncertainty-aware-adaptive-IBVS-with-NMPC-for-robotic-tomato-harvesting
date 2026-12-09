// D-106: persistent publisher for the GripperJoint weld commands.
//
// One process per ROS node, opened once and fed on stdin. It replaces one
// `ign topic -p` CLI run per request: MEASURED PP20 it7 (D-105), a CLI run
// took 1.9 s wall (median, under load) and 52-53 % of them delivered nothing,
// because each run is a fresh gz-transport node that publishes before
// discovery has found the plugin's subscriber. Here a topic is advertised
// once and kept; a message is published only when the publisher already
// has a connection, so a publish is not sent into the void.
//
// Protocol, one line each way:
//   ADV <topic>  -> "ADV <topic> <connected 0|1>"   advertise, do not publish
//   PUB <topic>  -> "PUB <topic> <connected 0|1> <published 0|1>"
//   anything else -> "ERR <reason>"
// The message type is ignition.msgs.Empty (GripperJoint attach/detach).
#include <ignition/msgs/empty.pb.h>
#include <ignition/transport/Node.hh>

#include <iostream>
#include <map>
#include <sstream>
#include <string>

int main()
{
  ignition::transport::Node node;
  std::map<std::string, ignition::transport::Node::Publisher> pubs;
  std::string line;
  std::cout << "READY" << std::endl;
  while (std::getline(std::cin, line))
  {
    std::istringstream in(line);
    std::string cmd, topic;
    in >> cmd >> topic;
    if ((cmd != "ADV" && cmd != "PUB") || topic.empty())
    {
      std::cout << "ERR bad command: " << line << std::endl;
      continue;
    }
    auto it = pubs.find(topic);
    if (it == pubs.end())
    {
      auto pub = node.Advertise<ignition::msgs::Empty>(topic);
      if (!pub)
      {
        std::cout << "ERR advertise failed: " << topic << std::endl;
        continue;
      }
      it = pubs.emplace(topic, pub).first;
    }
    const bool connected = it->second.HasConnections();
    if (cmd == "ADV")
    {
      std::cout << "ADV " << topic << " " << connected << std::endl;
      continue;
    }
    bool published = false;
    if (connected)
      published = it->second.Publish(ignition::msgs::Empty());
    std::cout << "PUB " << topic << " " << connected << " " << published << std::endl;
  }
  return 0;
}
