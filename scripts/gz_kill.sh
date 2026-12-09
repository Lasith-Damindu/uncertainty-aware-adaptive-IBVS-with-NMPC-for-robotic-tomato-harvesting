#!/usr/bin/env bash
# Kill every Gazebo Fortress server/GUI belonging to this workspace.
#
#   scripts/gz_kill.sh
#
# THE FORTRESS EQUIVALENT OF `pkill -9 -x gzserver`, AND IT IS NOT THE SAME
# COMMAND. Two facts make the obvious versions wrong here:
#
#   1. THE SERVER'S PROCESS NAME IS `ruby`, NOT `ign-gazebo-server`.
#      /usr/bin/ign is a Ruby script that loads the server as a library, so
#      `pkill -x ign-gazebo-server` matches nothing at all and exits 1 while
#      the simulator keeps running. That is worse than doing nothing: the next
#      launch then talks to a stale world. It was MEASURED during the port -
#      an acceptance run reported the clock already at sim t=338 s, and two
#      servers were serving the same world name, so a wrench went to one
#      instance while poses were read from the other.
#
#   2. `pkill -f "ign gazebo"` MATCHES THE SHELL THAT TYPES IT.
#      the development notes records this for Classic and it is just as true here: an -f
#      pattern is matched against every process's full command line, including
#      the shell running the pkill, which then kills itself and everything
#      after it in the command silently does not run.
#
#   3. MATCHING ON A MENTION IS NOT MATCHING ON A PROCESS. Any shell whose
#      command line merely QUOTES the words "ign gazebo" -- a heredoc, a
#      wrapper running this very script, an editor -- matches a naive pattern.
#      Two such shells were caught by a hand-rolled `ps | grep` during
#      development and looked exactly like leftover simulators.
#
# So the simulator match is ANCHORED at the start of the command line, after an
# optional interpreter prefix, rather than matched anywhere in it; and the
# script excludes itself, its parent shell, and any ps/grep helper.
#
# Note the leading [[:space:]]* in the pattern: `ps -eo pid=` right-aligns the
# pid, so an anchor of ^[0-9] silently matches nothing and this script then
# cheerfully reports "no Gazebo server running" while one is up. That is worse
# than the false positive it was written to fix, so it is verified against a
# live server, not just against the shells it must ignore.
set -u

self=$$
parent=$PPID

# ORPHANED WORKSPACE NODES ARE KILLED TOO, and that is the point of doing it
# here rather than by hand. `ros2 launch` killed by a timeout does not always
# take its children with it, and a surviving node is far worse than a surviving
# simulator: two check_sim processes were once found running 16 minutes apart,
# BOTH commanding the arm's velocity interface, so each was measuring a plant
# the other was driving. Nothing in either one's output said so.
orphans=$(ps -eo pid=,args= \
          | awk -v me="$self" -v pa="$parent" \
                '$1 != me && $1 != pa && /install\/ua_ibvs_sim\/lib|install\/ua_ibvs_perception\/lib|install\/tomato_detector\/lib|install\/ua_ibvs_rl\/lib|parameter_bridge|ros_gz_sim/ && !/gz_kill/ {print $1}')
if [ -n "${orphans}" ]; then
  echo "gz_kill: stopping orphaned workspace nodes ${orphans}"
  # shellcheck disable=SC2086
  kill -9 ${orphans} 2>/dev/null
fi

# ^[interpreter ]<path>ign|gz gazebo|sim  -- anchored, so a mention does not match.
gz_pat='^[[:space:]]*[0-9]+[[:space:]]+((/bin/)?(ba)?sh -c )?(ruby )?(/[^[:space:]]*/)?(ign|gz) (gazebo|sim)([[:space:]]|$)'
pids=$(ps -eo pid=,args= | grep -E "$gz_pat" | grep -v gz_kill \
       | awk -v me="$self" -v pa="$parent" '$1 != me && $1 != pa {print $1}')

if [ -z "${pids}" ]; then
  echo "gz_kill: no Gazebo server or GUI running"
  exit 0
fi

echo "gz_kill: stopping ${pids}"
# TERM first so the server can flush and release its transport sockets; a
# SIGKILLed server can leave a discovery entry that the next run tries to talk
# to for several seconds.
# shellcheck disable=SC2086
kill -TERM ${pids} 2>/dev/null
for _ in 1 2 3 4 5 6 7 8 9 10; do
  sleep 0.5
  still=$(ps -eo pid=,args= | grep -E "$gz_pat" | grep -v gz_kill \
          | awk -v me="$self" -v pa="$parent" '$1 != me && $1 != pa {print $1}')
  [ -z "${still}" ] && { echo "gz_kill: stopped cleanly"; exit 0; }
done

echo "gz_kill: still up after 5 s, sending KILL to ${still}"
# shellcheck disable=SC2086
kill -9 ${still} 2>/dev/null
sleep 1
echo "gz_kill: done"
