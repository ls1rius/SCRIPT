# LaViLa 字幕与人工叙述的逐秒对照（5 个案例）

来源：`workdirs/Q4-narration-replay-399-20261112-r1/`。同一读者（Qwen2.5-VL-7B）、同一呈现方式，只有观察内容不同。案例按题目顺序在每类中取最靠前的，未按内容挑选。`*` 标出正确选项。


## LaViLa 答错 → 人工叙述答对

题目 `cd384dae-4229-4fa5-9fed-e4b5a1432f29`

**问题**：Can you summarize the main stages of the video, from the start to when the character interacts with the wood cutting machine?

- A：The video starts with the character picking up a piece of wood and a saw. he then uses the saw to cut the wood to size. next, he places the wood under a shelf and secures it in place. finally, he interacts with the wood cutting machine by inserting a piece of wood into it and cutting it to size.
- B：The video begins with the character picking up a piece of wood and a hammer. he proceeds by using the hammer skillfully to nail the wood securely to the wall. next, he strategically places the wood under a shelf and firmly secures it in place. lastly, he interacts with the wood cutting machine by carefully inserting a piece of wood into it and cutting it to the desired size.
- C：The video commences with the character picking up a wooden piece and a screwdriver tool. he then skillfully utilizes the screwdriver to attach the wood firmly onto the wall. subsequently, he situates the wood underneath a shelf, securing it in its position. in conclusion, he engages with the sophisticated wood cutting machine, introducing a separate wood piece and precisely cutting it to the desired size.
- D：The video commences with the character picking up a piece of wood and a paintbrush. subsequently, he utilizes the paintbrush to apply paint on the wood. following this, he carefully places the wood under a shelf, securing it firmly in place. at last, he engages with the wood cutting machine by inserting a piece of wood into it, skillfully cutting it to the desired size.
- E *：The video starts with the character picking up a piece of wood and an impact driver. he then uses the impact driver to drill holes in the wood. next, he places the wood under a shelf and secures it in place. finally, he interacts with the wood cutting machine by inserting a piece of wood into it and cutting it to size.

| 读者输入 | 行数 | 读者答案 | 是否正确 |
|---|---|---|---|
| 不给观察 | 0 | A | 错 |
| SCRIPT 保留的 LaViLa 字幕 | 142 | A | 错 |
| 全部 LaViLa 字幕 | 165 | A | 错 |
| 人工叙述（第一位） | 27 | E | 对 |
| 人工叙述（第二位） | 27 | E | 对 |
| 人工叙述（两位合并） | 54 | E | 对 |

| 秒 | LaViLa 字幕 | 人工叙述（第一位） | 人工叙述（第二位） |
|---|---|---|---|
| 0 | C places the wood on the table saw |  |  |
| 1 | C trims the fence of the wood carving machine with the wood trimmer in his right hand. |  |  |
| 2 | C places the wood on the table saw with his left hand. |  | holds the wood |
| 3 | C turns the wood |  |  |
| 4 | C turns the wood |  |  |
| 5 | C moves the wood |  |  |
| 6 | C holds wood |  |  |
| 7 | C picks the wood cutter machine |  |  |
| 8 | C puts the wood on the table saw machine. | C picks a nail from the work bench with his left hand. |  |
| 9 | C picks a wood from the table saw |  |  |
| 10 | C walks towards the workbench. | C carries the plank with his left hand. |  |
| 11 | # C C walks around |  |  |
| 12 | C walks towards the shelf. |  |  |
| 13 | C walks around the workshop |  | walks towards the woods |
| 14 | C picks a sandpaper | C drops the nails in the box with his left hand. |  |
| 15 | C fixes the drill | C holds the wood and the impact driver with his hands. | C walks on the floor |
| 16 | C walks around the workshop |  |  |
| 17 | C holds the wood cutter with both hands. |  |  |
| 18 | C holds the drill |  |  |
| 19 | C removes a drill bit from the drill |  |  |
| 20 | C puts a drill bit in the tool box |  |  |
| 21 | C places the drill bit on the tool box |  |  |
| 22 | C puts the screw in the drill bit box |  |  |
| 23 | C picks a screw from the drawer |  |  |
| 24 | C picks the drill bit from the drill |  |  |
| 25 | C takes a bolt from the tool box |  |  |
| 26 | C picks a bolt from the table |  |  |
| 27 | C puts the drill bit on the drill bit holder |  |  |
| 28 | C picks a drill bit |  |  |
| 29 | C places the drill bit on the drill |  |  |
| 30 | C drops the drill bit on the table |  |  |
| 31 | C removes the chuck from the drill chuck |  |  |
| 32 | C picks a bolt from the drilling machine |  |  |
| 33 | C holds the drill bit on the table. |  |  |
| 34 | C puts the drill bit on the drill machine |  |  |
| 35 | C picks the drill bit from the table |  |  |
| 36 | C puts the drill bit in the drill |  |  |
| 37 | C picks a drill bit from the drawer |  |  |
| 38 | C puts the drill bit on the tool box |  |  |
| 39 | C drops the drill bit on the drawer | C picks a drill bit from the red drill bit box with his left hand. |  |
| 40 | C picks the drill bit from the drill |  |  |
| 41 | C picks a screw from the drawer |  |  |
| 42 | C removes the drill bit from the drill |  |  |
| 43 | C removes the screw in the drill bit |  |  |
| 44 | C picks the drill bit from the drill machine |  |  |
| 45 | C picks the drill bit with both hands |  |  |
| 46 | C places the drill on the plank. | C picks the wood from his right arm with his left hand. |  |
| 47 | C walks around the workshop |  | C walks on the floor |
| 48 | C walks around the workshop |  |  |
| 49 | C holds the wood |  | C rests the wood on his arm |
| 50 | C cleans wood |  | C tightens the drilling gun |
| 51 | C removes the wood with the left hand |  |  |
| 52 | C walks around |  |  |
| 53 | C touches the wood |  |  |
| 54 | C walks around |  | C walks on the floor |
| 55 | C removes a piece of wood from the wood with his left hand. |  |  |
| 56 | C holds a wood | C stands the wood on the floor with his left hand. |  |
| 57 | c places the wood on the table |  | C puts the wood and the drilling gun on the floor |
| 58 | C picks the drill machine on the floor | C places the impact driver on the floor with his right hand. |  |
| 59 | C removes the wood from the plank with his right hand. | C places the wood under a wooden shelf with his hands. |  |
| 60 | C picks the wood from the woodworking machine with both hands. |  |  |
| 61 | C walks into the room. |  |  |
| 62 | C picks the wood |  |  |
| 63 | C moves the wood plank on the floor with both hands. |  |  |
| 64 | C touches the wood |  |  |
| 65 | C puts the wood on the wooden board |  |  |
| 66 | C places wood on the wood |  |  |
| 67 | C takes a timber |  |  |
| 68 | C Picks the sand paper. | C sleeps on the floor. |  |
| 69 | C picks the saw |  | C sits on the floor |
| 70 | C bends down | C picks the impact driver with his right hand. | C picks the drill from the floor |
| 71 | C moves his feet |  |  |
| 72 | C touches the ground |  |  |
| 73 | C bends down |  |  |
| 74 | C wipes the wood |  |  |
| 75 | C adjusts the wood on the wood plank with his left hand. |  |  |
| 76 | C picks the wood |  |  |
| 77 | C places the wood on the wall |  | C adjusts the wood on the floor |
| 78 | C moves the wood on the wall |  |  |
| 79 | C places the wood on a stack of wood on the floor. |  |  |
| 80 | C places the piece of wood on the wooden plank |  |  |
| 81 | C places the wood on the wall |  |  |
| 82 | C places the wood on the wall |  |  |
| 83 | C picks another wood from the wood position |  |  |
| 84 | C places the piece of wood on the wood |  |  |
| 85 | C turns the wood |  |  |
| 86 | C holds the wood | C drags out the wood under the shelf with his hands. |  |
| 87 | C removes the screw on the wood with the drilling machine. | C removes a screw from the wood with his right hand. | C unfastens the screw on the wood |
| 88 | C puts the wood on the wood cutter |  |  |
| 89 | C moves the wood |  |  |
| 90 | C cuts the wood with the electric saw machine |  |  |
| 91 | C measures the wood with the wood planer |  |  |
| 92 | C picks a wood |  |  |
| 93 | C places the drill bit in the machine |  |  |
| 94 | C places the wood on the wood cutting machine with her right hand. | C places the screw on the wooden shelf with his right hand. | C puts the screw on the wood |
| 95 | C picks the wood with his right hand | C removes a screw from the wood with his right hand. | C unfastens the screw on the wood |
| 96 | C lifts a wood plank from the wooden plank with both hands. | C holds the wood with his left hand. / C removes the screw from the wood with his right hand. |  |
| 97 | C places the plank in his hands on the wooden plank on the frame. |  |  |
| 98 | C puts the wood on the shelf. |  |  |
| 99 | C places the plank on the upper part of the second shelf of the second room with both hands. |  |  |
| 100 | C moves the timber |  |  |
| 101 | C aligns a wood on a wood holder |  |  |
| 102 | C aligns the timber on the wood |  |  |
| 103 | C puts the wood on the shelf | C places the screw on the wooden shelf with his right hand. | C puts the screw on the wood |
| 104 | C places the wood on the wood planks on the work table with both hands. |  |  |
| 105 | C puts the piece of wood on the middle of the shelf | C removes a screw from the wood with his right hand. | C unfastens the screws on the wood |
| 106 | C moves the pieces of wood on the wood structure |  |  |
| 107 | C places the chisel in the wood frame |  |  |
| 108 | C removes the metal bar from the wood |  |  |
| 109 | C holds the wood |  |  |
| 110 | C puts the piece of wood on the wood | C removes a screw from the wood with his right hand. |  |
| 111 | C removes the small wood from the wood |  |  |
| 112 | C places a  ruler on the wood |  |  |
| 113 | C places a square on the wood |  |  |
| 114 | C picks a wood | C places the screws on the wooden shelf with his right hand. | C puts the screws on the wood |
| 115 | C pushes the wood out of the wood plank. |  |  |
| 116 | C picks a plank from the wood on the work table with his right hand. | C places the wood under the wooden shelf with his hands. | C places the screws on the floor |
| 117 | C adjusts the pieces of wood on the table. |  |  |
| 118 | C picks a wood from the wood |  | C adjusts the wood with screws |
| 119 | C picks a piece of wood on the wall. |  |  |
| 120 | C places the wood on the wooden slab |  |  |
| 121 | C places wood on the wall |  |  |
| 122 | C picks the wood with his right hand. |  |  |
| 123 | C puts the piece of wood on the other side of the board |  |  |
| 124 | C picks a wood plank from a workbench with his right hand. |  |  |
| 125 | C picks a wood |  |  |
| 126 | C picks a wood |  |  |
| 127 | C places the piece of wood on the wood slab with his right hand. |  |  |
| 128 | C places the timber on the wall |  |  |
| 129 | C places the wood on the wood with his left hand. |  |  |
| 130 | C holds the wood |  |  |
| 131 | C adjusts the wood |  |  |
| 132 | C places the wood on the floor |  |  |
| 133 | C moves the wood |  |  |
| 134 | C puts the wood in the hole of the wood cutting machine with his left hand. |  |  |
| 135 | C fixes the plank on the wood with both hands. |  |  |
| 136 | C aligns the pieces of wood on the top of the second wood plank with his hands. |  |  |
| 137 | C holds the wood |  |  |
| 138 | C puts the screw driver down | C stands up. | C sits on the floor |
| 139 | C picks a tape measure |  |  |
| 140 | C picks the wood |  |  |
| 141 | C walks towards a plank. | C walks towards the wooden cupboard. |  |
| 142 | C walks around the room |  | C walks on the floor |
| 143 | C stares at the workshop |  |  |
| 144 | C walks to a workshop. |  |  |
| 145 | C walks towards the workbench. |  |  |
| 146 | C walks to the other side of the workshop. |  |  |
| 147 | C picks a cardboard | C picks a small wood from the workshop table with his right hand. | C picks a piece of wood on the working desk |
| 148 | C picks a sand paper from the table with his right hand. |  |  |
| 149 | C places the wood on the table |  |  |
| 150 | C moves around the workshop |  |  |
| 151 | C looks around the workshop |  |  |
| 152 | C picks a piece of wood on the table |  |  |
| 153 | C picks the pieces of wood on the table |  | C picks a piece of wood on the working desk |
| 154 | C moves the piece of wood on the workbench |  |  |
| 155 | C picks a piece of wood from the table. |  |  |
| 156 | C picks a piece of wood from the wooden plank. |  |  |
| 157 | C puts the wooden plank on the table. |  |  |
| 158 | C places the other plank on the table. | C picks a small wood from the workshop table with his left hand. |  |
| 159 | C moves the pieces of wood on the table |  |  |
| 160 | C  checks the piece of wood |  |  |
| 161 | C turns around the room |  |  |
| 162 | C walks around the workshop |  |  |
| 163 | C walks towards the wood planks |  | C walks on the floor |
| 164 | C walks around the room |  |  |
| 165 | C walks around the room |  |  |
| 166 | C picks the wood cutting machine | C places a wood on the wood cutting machine with his right hand. | C puts the piece of wood on the working desk |
| 167 | C holds the wood with his left hand |  |  |
| 168 | C pushes the wood through the fence |  | C cuts the piece of wood on the wood cutter |
| 169 | C moves the wood cutting machine with both hands |  |  |
| 170 | C cuts the wood plank with the wood cutter in his hands. |  |  |
| 171 | C moves the wood on the table saw |  |  |
| 172 | C moves the  table saw machine |  |  |
| 173 | C moves the wood on the table saw |  |  |
| 174 | C lifts the wood from the table saw |  |  |
| 175 | C pushes the wood on the table saw with the wood smoothing machine in his right hand. |  |  |
| 176 | C moves the wood cutter |  |  |
| 177 | C holds the wood cutter machine |  |  |
| 178 | C walks towards a table saw. |  | C looks underneath the woodcutter |
| 179 | C places the wood cutter on the floor |  |  |

## LaViLa 答错 → 人工叙述答对

题目 `edd710a7-0f50-45dc-8619-de4bcaedee9b`

**问题**：In what ways does c manipulate and interact with the phone throughout the video, and how does this relate to the other tasks performed?

- A *：C manipulates and interacts with the phone throughout the video by holding it, operating it, and dropping it. he holds the phone with both hands at the beginning of the video, then switches to holding it with his left hand. he operates the phone with his right hand while holding it with his left hand. he drops the phone on a chair and then picks it up again. he operates the phone with his right hand after picking it up.
- B：Throughout the video, c skillfully manipulates and actively interacts with the phone by capturing pictures and recording videos. initially, he holds the phone securely with both hands, later switches to his left hand only. effortlessly, he snaps a picture using his right hand while still holding the phone with his left hand. accidentally, he drops the phone onto a chair, quickly retrieves it, and then proceeds to record a video using his right hand after picking it up.
- C：C manipulates and interacts with the phone throughout the video by texting and calling people. he holds the phone with both hands at the beginning of the video, then switches to holding it with his left hand. he texts with his right hand while holding the phone with his left hand. he drops the phone on a chair and then picks it up again. he calls someone with his right hand after picking it up.
- D：C manipulates and interacts with the phone throughout the video by listening to music and watching videos. he holds the phone with both hands at the beginning of the video, then switches to holding it with his left hand. he listens to music with his right hand while holding the phone with his left hand. he drops the phone on a chair and then picks it up again. he watches a video with his right hand after picking it up.
- E：C manipulates and interacts with the phone throughout the video by playing games and browsing the internet. he holds the phone with both hands at the beginning of the video, then switches to holding it with his left hand. he plays a game with his right hand while holding the phone with his left hand. he drops the phone on a chair and then picks it up again. he browses the internet with his right hand after picking it up.

| 读者输入 | 行数 | 读者答案 | 是否正确 |
|---|---|---|---|
| 不给观察 | 0 | B | 错 |
| SCRIPT 保留的 LaViLa 字幕 | 49 | B | 错 |
| 全部 LaViLa 字幕 | 165 | E | 错 |
| 人工叙述（第一位） | 33 | A | 对 |
| 人工叙述（第二位） | 50 | B | 错 |
| 人工叙述（两位合并） | 83 | A | 对 |

| 秒 | LaViLa 字幕 | 人工叙述（第一位） | 人工叙述（第二位） |
|---|---|---|---|
| 0 | C shows the phone to the man D. |  |  |
| 1 | C watches the video. | C adjusts his right hand on the phone. |  |
| 2 | C looks around |  | C looks around |
| 3 | C picks a book from the drawer |  |  |
| 4 | C puts phone down | C holds the phone with his right hand. |  |
| 5 | C takes a phone from the man X with his right hand. | C holds the phone with both hands. | C looks at the phone |
| 6 | C lowers her left hand. |  | C holds the phone with both hands |
| 7 | C stretches hand towards the phone |  | C looks at the phone |
| 8 | C watches on the phone |  |  |
| 9 | C  plays game on the phone |  |  |
| 10 | person X plays game on the phone |  |  |
| 11 | C plays game on the phone |  |  |
| 12 | C watches a video on the phone |  |  |
| 13 | C plays game on the phone |  |  |
| 14 | C plays game on the phone |  |  |
| 15 | C plays the game on the phone |  |  |
| 16 | C looks at the phone |  |  |
| 17 | C looks at the phone |  |  |
| 18 | C moves the left hand on the game pad |  |  |
| 19 | C looks at the phone |  |  |
| 20 | C plays game on the phone |  |  |
| 21 | C watches a video on phone |  |  |
| 22 | C plays game on the phone |  |  |
| 23 | C watches the video on the phone |  |  |
| 24 | C watches video on the phone |  |  |
| 25 | C looks at the watch |  |  |
| 26 | C watches a video on phone |  |  |
| 27 | C watches video on the phone |  |  |
| 28 | C plays game on the phone |  |  |
| 29 | C watches game on phone |  |  |
| 30 | C watches video on the phone |  |  |
| 31 | C plays game on the phone |  |  |
| 32 | person X plays game on the phone. |  |  |
| 33 | C looks at the phone |  |  |
| 34 | C watches on the phone |  |  |
| 35 | C plays the game on the phone |  |  |
| 36 | C plays the game on the phone |  |  |
| 37 | C looks at the phone. |  |  |
| 38 | C plays the game on the phone |  |  |
| 39 | C plays game on the phone |  |  |
| 40 | C plays game on the phone |  |  |
| 41 | person Q plays game on the phone |  |  |
| 42 | C plays the game on the phone |  |  |
| 43 | C plays game on the phone |  |  |
| 44 | C taps the phone screen |  |  |
| 45 | C taps the phone on the right hand |  |  |
| 46 | C shakes the right hand |  |  |
| 47 | C taps the phone |  |  |
| 48 | C looks at the phone |  |  |
| 49 | C picks a book from the drawer |  | C looks around / C looks outside |
| 50 | C looks around the house |  |  |
| 51 | C turns on the television | C holds the phone with his left hand. | C looks at the phone |
| 52 | C taps the phone | C operates the phone in his left hand with his right hand. | C presses the screen of phone with right hand |
| 53 | C moves the phone |  | C looks at the phone |
| 54 | C stretches' the left hand | C holds the phone with both hands. |  |
| 55 | person X puts the phone on the mat |  |  |
| 56 | C watches video on the phone |  |  |
| 57 | man X moves the bottle. |  |  |
| 58 | man X holds the phone with both hands. |  |  |
| 59 | C operates the phone |  |  |
| 60 | C operates a phone |  |  |
| 61 | C scrolls on the phone |  |  |
| 62 | C taps the phone |  |  |
| 63 | C scrolls the phone |  |  |
| 64 | C taps the phone with his right hand |  |  |
| 65 | C scrolls the phone |  |  |
| 66 | C looks at his phone |  |  |
| 67 | C puts down the phone | C holds the phone with his left hand. | C removes the hand from the phone |
| 68 | C puts the phone on the lap |  |  |
| 69 | C stretches left hand |  |  |
| 70 | C pulls the watch on his leg |  |  |
| 71 | C puts the phone down | C holds the phone with both hands. / C adjusts his left hand on the phone. | C holds the phone with both hands |
| 72 | C puts the phone down | C operates the phone in both hands with his left hand. |  |
| 73 | C touches the phone | C holds the phone with his right hand. / C passes the phone from his right hand to his left hand. | C removes the right hand from the phone |
| 74 | C passes the phone to her left hand. | C operates the phone with his left hand. | C holds the phone with left hand / C uses the phone |
| 75 | C looks at the phone. |  |  |
| 76 | C operates the phone with his right hand. |  |  |
| 77 | C operates phone |  | c taps his phones screen |
| 78 | C holds the phone with both hands. |  |  |
| 79 | C looks around the house |  |  |
| 80 | C looks around |  | c looks around |
| 81 | C looks around the room |  |  |
| 82 | C looks around |  |  |
| 83 | C uses a phone |  |  |
| 84 | C puts the phone on the right hand. |  | c taps his phones screen |
| 85 | C operates a phone. |  | c scrolls his phone |
| 86 | C holds the phone with both hands |  |  |
| 87 | C scrolls the phone. |  |  |
| 88 | C operates the phone with his right hand. |  |  |
| 89 | C holds the phone with both hands. |  |  |
| 90 | C scrolls on the phone |  |  |
| 91 | C uses the phone. |  |  |
| 92 | C holds a phone on the arm of a man D. | C drops the phone in his left hand on a chair . |  |
| 93 | C puts down his phone |  | c drops his phone on the chair |
| 94 | C opens the door |  | c stands up |
| 95 | C walks towards the door |  |  |
| 96 | C removes the camera |  | c walks to the door |
| 97 | C turns to the door | C opens a door with his left hand |  |
| 98 | C walks to a wall. |  | c opens the door |
| 99 | C walks towards the door |  |  |
| 100 | C walks towards the shop |  | c steps outside the door |
| 101 | C stares at the cooker |  |  |
| 102 | C looks at the gas cooker |  |  |
| 103 | C walks towards a table |  | c looks around the parking |
| 104 | C walks to a front door. |  |  |
| 105 | C walks to a door in the building. |  |  |
| 106 | C walks into a building. |  | c gets back inside the room |
| 107 | C opens the door with his right hand. |  |  |
| 108 | C walks around |  |  |
| 109 | C looks at the rack |  |  |
| 110 | C walks towards a wall. |  |  |
| 111 | C moves the hand | C picks the phone from the chair with his right hand. |  |
| 112 | C moves a phone on the table with his right hand. |  | c picks the phone on the chair |
| 113 | C holds the phone with his right hand. | C operates the phone in his right hand. |  |
| 114 | C holds the phone with both hands. |  | c taps his phones screen |
| 115 | C holds the phone with both hands |  |  |
| 116 | C operates the phone |  |  |
| 117 | C presses the phone with both hands. |  |  |
| 118 | C looks at the phone. |  |  |
| 119 | C uses phone |  | c looks at himself from the phones camera |
| 120 | C watches video on the phone. |  |  |
| 121 | C takes a video of the group of people. |  |  |
| 122 | C takes pictures with the phone |  |  |
| 123 | C watches a video in the phone's screen. |  | c records himself with the camera |
| 124 | C watches a video on the phone. |  |  |
| 125 | C operates the phone in his hands with his right hand. |  |  |
| 126 | C operates the phone in his right hand with his left hand. |  |  |
| 127 | C passes the phone to his right hand. |  |  |
| 128 | C holds the phone with both hands. |  |  |
| 129 | C operates the phone with his right hand. |  | c taps his phones screen |
| 130 | C swipes the phone with both hands |  | c scrolls his phone |
| 131 | C places his right hand on the charger on the wall. |  |  |
| 132 | C switches on the socket | C removes a cable from a charger in a socket with his left hand. | c removes his phone charger |
| 133 | C turns on the light | C drops the cable on the chair with his left hand. | c unplugs his charger from the plug / c drops the charger on the chair |
| 134 | C puts a shopping bag on the counter | C removes a drawer handle with his left hand. | c turns to the drawers |
| 135 | C touches the book |  | c pulls the drawer handle |
| 136 | C touches the phone |  |  |
| 137 | C presses the phone | C removes a key from the drawer with his left hand. |  |
| 138 | C looks at the book |  |  |
| 139 | C puts a phone on a cabinet | C inserts the key in the drawer with his left hand. |  |
| 140 | C opens a drawer |  | c puts back the drawer handle in the drawer |
| 141 | C looks at the drawer | C  opens the drawer with his left hand |  |
| 142 | C touches a button on the cabinet with his left hand. |  |  |
| 143 | C touches the tablet |  |  |
| 144 | C operates the computer |  | c opens the drawer |
| 145 | C puts the phone in the drawer |  |  |
| 146 | C touches a phone |  |  |
| 147 | C looks at the drawer |  |  |
| 148 | C touches the phone | C  drops his phone on a freezer with his right hand. |  |
| 149 | C picks a packet of milk from the drawer | C adjusts some books in the drawer with both hands | c puts his phone on top of the cupboard |
| 150 | C moves the packet in the fridge |  | c holds the book inside the drawer |
| 151 | C holds the  plastic container |  |  |
| 152 | C picks a book from the cabinet |  |  |
| 153 | C picks up a book |  | c holds the books inside the drawer with both hands |
| 154 | C picks a paper |  |  |
| 155 | C holds the paper in his left hand. |  |  |
| 156 | C picks a candle lighter | C adjusts a nose mask in the drawer with his hands |  |
| 157 | C puts the pencil in the shelf |  | c picks a mask inside the drawer |
| 158 | C picks the  plastic cover from the shelf |  | c drops the mask inside the drawer |
| 159 | C moves around | C closes the drawer with his hands. |  |
| 160 | C opens the door of a shelf with his right hand. | C  opens a drawer with his right  hand | c holds another drawer on the cupboard / c opens another drawer on the cupboard |
| 161 | C moves the hand |  |  |
| 162 | C picks a pack of earphones from a shelf with her right hand. | C picks a cable with his right hand from the drawer |  |
| 163 | C holds the packet with the left hand |  | c picks a cable from the cupboard |
| 164 | C picks the bottle |  |  |
| 165 | C picks a plug | C  attaches the cable to the charger in the socket |  |
| 166 | C picks a power socket |  | c inserts the cable in the plug |
| 167 | C picks a cable from the socket |  |  |
| 168 | C presses the wireless device | C drops the charger in his hands on a scale |  |
| 169 | C removes a phone from the packet |  |  |
| 170 | C puts the phone on the table. |  |  |
| 171 | C holds the power meter with his left hand. |  |  |
| 172 | C picks a paper | C closes the drawer with his right hand |  |
| 173 | C picks a paper |  | c turns to the cupboard / c closes the lower drawer |
| 174 | C Picks a ruler |  |  |
| 175 | C Picks a piece of wood |  |  |
| 176 | C moves the hand |  |  |
| 177 | C removes the pencil from the wood file. | C fixes the drawer handle with his right hand. |  |
| 178 | C puts the stick on the screw |  | c places the drawer holder on the drawer |
| 179 | C removes the salt from the weighing machine |  |  |

## LaViLa 答对 → 人工叙述答错

题目 `d0bbd7fa-2a15-4c25-ab06-adc7d04bce7b`

**问题**：Considering the variety of activities c performs in the video, can you identify and describe two distinct types of activities and their significance in the overall scenario?

- A：C's actions can be divided into two types: yoga exercises and dance exercises.
- B：C's actions can be divided into two types: martial arts exercises and stretching exercises.
- C：C's actions can be divided into two types: warm-up exercises and cool-down exercises.
- D：C's actions can be divided into two types: cardio exercises and strength-training exercises.
- E *：C's actions can be divided into two types: warm-up exercises and stretching exercises.

| 读者输入 | 行数 | 读者答案 | 是否正确 |
|---|---|---|---|
| 不给观察 | 0 | E | 对 |
| SCRIPT 保留的 LaViLa 字幕 | 111 | E | 对 |
| 全部 LaViLa 字幕 | 156 | E | 对 |
| 人工叙述（第一位） | 29 | E | 对 |
| 人工叙述（第二位） | 65 | B | 错 |
| 人工叙述（两位合并） | 94 | B | 错 |

| 秒 | LaViLa 字幕 | 人工叙述（第一位） | 人工叙述（第二位） |
|---|---|---|---|
| 0 | C  pulls the  right leg |  |  |
| 1 | C stretches the hands |  | C lowers his whole body down the mat |
| 2 | C exercises with the group |  | C raises his whole body up / C lowers his whole body down the mat |
| 3 | C stretches his hands |  | C raises his whole body up |
| 4 | C stretches the hands |  |  |
| 5 | C does push ups |  | C lowers his whole body down the mat / C raises his whole body up |
| 6 | C moves the right leg |  |  |
| 7 | C lifts the mat from the ground |  | C lowers his whole body down the mat |
| 8 | C Moves the hands |  | C raises his whole body up |
| 9 | C lifts up the mat |  | C lowers his whole body down the mat |
| 10 | C does sit ups |  | C raises his whole body up |
| 11 | C  pulls the mat |  | C kneels on the mat |
| 12 | C moves the right hand |  |  |
| 13 | C Moves the right hand | C stands from the yoga mat. | C removes his hands off the mat |
| 14 | C moves his legs |  |  |
| 15 | C moves his left hand | C walks around the mat. | C stands up |
| 16 | C walks forward |  | C walks around |
| 17 | C walks towards the ground. |  |  |
| 18 | C turns towards a woman W. | C twist both of his wrist. |  |
| 19 | C walks around the compound. |  | C twists his fists |
| 20 | C walks towards the wall. |  |  |
| 21 | C pulls his right leg. | C twist his right palm. |  |
| 22 | C does exercise |  | C moves his hands |
| 23 | C does exercise with the friends | C swing both his hands. |  |
| 24 | C walks towards the treadmill |  |  |
| 25 | C puts hands together | C places his right hand on his chest. / C raises his left hand. |  |
| 26 | C moves his hands | C taps his chest with his right hand. | C places his right hand on the left side |
| 27 | C wipes his hands on his shirt | C drops his right hand to his side. |  |
| 28 | C moves his right hand |  | C removes his hand off his left side |
| 29 | C walks on the pathway |  | C walks around |
| 30 | C moves the left hand |  |  |
| 31 | C walks around |  |  |
| 32 | C walks around |  |  |
| 33 | C moves the left hand |  |  |
| 34 | C walks on the playground |  |  |
| 35 | C walks on the pavement |  |  |
| 36 | C walks around the compound. |  |  |
| 37 | C moves the left hand |  |  |
| 38 | C Moves the legs forward |  |  |
| 39 | C walks around the area |  |  |
| 40 | C moves around |  |  |
| 41 | C moves his left leg |  |  |
| 42 | C  walks forward |  |  |
| 43 | C walks on the pavement |  |  |
| 44 | C walks on the mat |  |  |
| 45 | C moves his left hand |  |  |
| 46 | C walks on the mat |  |  |
| 47 | C walks around the compound |  |  |
| 48 | C walks around |  |  |
| 49 | C moves the right hand |  |  |
| 50 | C drops his right hand. |  |  |
| 51 | C moves his body |  |  |
| 52 | C moves backward |  |  |
| 53 | C moves towards the wall |  |  |
| 54 | C moves his hands | C scratches his right hand with his left hand. |  |
| 55 | C scratches his hands |  | C scratches his hand |
| 56 | C wipes his hands |  |  |
| 57 | C scratches his left hand |  |  |
| 58 | C puts the hand on the thighs | C places both hands by his side. |  |
| 59 | C moves backwards |  |  |
| 60 | C Stops to do exercise | C places both hands on the mat. | C places his hands on the mat |
| 61 | C moves his left leg on the mat | C places both knees on the mat. | C kneels on the mat |
| 62 | C  stretches the left hand |  |  |
| 63 | C moves the hands |  | C moves his hands forward |
| 64 | C moves his body |  |  |
| 65 | C moves the hands |  |  |
| 66 | C moves the body |  |  |
| 67 | C moves the body | C lifts his knees from the mat. |  |
| 68 | C does exercise |  | C moves his legs backwards |
| 69 | C does press ups |  | C raises his body up |
| 70 | C moves the hands on the mat |  |  |
| 71 | C Stretches his hands |  |  |
| 72 | C moves his hands | C does push ups on a mat. |  |
| 73 | C stretches the hands |  | C lowers his body on the mat |
| 74 | C bends down |  |  |
| 75 | C moves the hands |  |  |
| 76 | C holds the mat |  | C raises his body up |
| 77 | C stretches his legs |  | C lowers his body on the mat |
| 78 | C lowers the hands |  | C raises his body up |
| 79 | C stretches the right leg |  |  |
| 80 | C raises the right hand |  | C lowers his body on the mat |
| 81 | C moves the hands down |  | C raises his body up / C lowers his body on the mat |
| 82 | C bends down |  | C raises his body up |
| 83 | C moves the right hand |  | C lowers his body on the mat |
| 84 | C lifts the right leg |  | C raises his body up |
| 85 | C moves the mat on the ground |  |  |
| 86 | C Moves on the mat |  |  |
| 87 | C lifts the  left leg |  |  |
| 88 | C puts down the yoga mat |  |  |
| 89 | C puts the hands on the ground |  | C lowers his body on the mat |
| 90 | C lifts the yoga mat |  | C raises his body up / C lowers his body on the mat |
| 91 | C stretches the hands |  | C raises his body up |
| 92 | C moves the hands |  | C lowers his body on the mat |
| 93 | C lowers the body | C places both knees on the mat. | C raises his body up |
| 94 | C  lifts the mat up |  | C kneels on the mat |
| 95 | C  puts the hands on the mat |  |  |
| 96 | C stretches the legs | C does knee push ups on the mat. |  |
| 97 | C moves the hands down |  | C lowers his body on the mat |
| 98 | C  stretches the hands |  | C raises his body up |
| 99 | C stretches both hands |  | C lowers his body on the mat |
| 100 | C moves the hands down |  | C raises his body up |
| 101 | C  moves both hands | C stands up from the mat. |  |
| 102 | C stretches the left leg |  | C moves his hand backwards |
| 103 | C  lifts his left leg |  | C stands up |
| 104 | C lifts his hands up | C drops both his hand by his side. | C adjusts the camera |
| 105 | C Moves his hands | C walks around the mat. |  |
| 106 | C moves his left hand backwards |  | C walks around |
| 107 | C walks on the pavement |  |  |
| 108 | C moves his right leg forward |  |  |
| 109 | C moves his body |  |  |
| 110 | C moves his body to the right |  |  |
| 111 | C moves the legs |  |  |
| 112 | C walks on the field |  |  |
| 113 | C places both hands on his left lap | C twist his palms together. |  |
| 114 | C Moves the hands | C drops both his hand by his side. | C puts his hands together |
| 115 | C walks on the pavement |  | C lets go off his hands |
| 116 | C Walks towards the gym |  | C walks around |
| 117 | C moves around |  |  |
| 118 | C moves around |  |  |
| 119 | C  turns around |  |  |
| 120 | C moves backwards |  |  |
| 121 | C moves around |  |  |
| 122 | C moves the right hand |  |  |
| 123 | C walks around |  |  |
| 124 | C moves his legs |  |  |
| 125 | C crosses his legs. |  |  |
| 126 | C walks on the field | C rubs his chest with his left hand. | C places his left hand on his left rib side |
| 127 | C Moves around the field |  |  |
| 128 | C does exercise | C drops his left hand to his side. |  |
| 129 | C moves his body |  | C removes his left hand from his left rib side |
| 130 | C  walks around |  |  |
| 131 | C walks towards the ground |  |  |
| 132 | C jumps down |  |  |
| 133 | C walks around |  |  |
| 134 | C walks on the mat |  |  |
| 135 | C walks on the mat |  |  |
| 136 | C moves his legs |  |  |
| 137 | C walks around |  |  |
| 138 | C walks on the ground |  |  |
| 139 | C walks on the ground |  |  |
| 140 | C walks around |  |  |
| 141 | C walks on the pavement |  |  |
| 142 | C walks on the pavement |  |  |
| 143 | C moves the legs |  |  |
| 144 | C walks around |  |  |
| 145 | C walks towards a man X. |  |  |
| 146 | C walks around |  |  |
| 147 | C walks on the ground |  |  |
| 148 | C moves his left leg |  |  |
| 149 | C lifts his left hand | C drops his right hand to his side. |  |
| 150 | C walks around the compound |  |  |
| 151 | C walks towards the gym |  |  |
| 152 | C moves around |  |  |
| 153 | C jumps backwards |  |  |
| 154 | C turns to the left |  |  |
| 155 | C Walks toward the yoga mat |  |  |
| 156 | C Moves the left hand |  |  |
| 157 | C stretches his left leg forward. |  |  |
| 158 | C moves his left leg | C stops walking. / C places both of his hand on his waist. | C holds his waist |
| 159 | C Moves the hands |  |  |
| 160 | C moves his hands |  |  |
| 161 | C looks at the ground |  |  |
| 162 | C moves his left leg |  |  |
| 163 | C adjusts camera |  |  |
| 164 | C Moves his legs | C drops both hands to his side. / C squats. |  |
| 165 | C does the exercise with both hands |  | C moves his legs |
| 166 | C drops both hands |  |  |
| 167 | C does some exercises |  | C stands straight |
| 168 | C exercises with the group of people. |  |  |
| 169 | C stretches both hands. |  | C stands straight |
| 170 | C does some exercises |  | C stands straight |
| 171 | C stretches both hands. |  |  |
| 172 | C does the splits |  | C stands straight |
| 173 | C Raises hands |  |  |
| 174 | C Moves up |  | C stands straight |
| 175 | C lifts the upper body |  |  |
| 176 | C does the exercise |  | C stands straight |
| 177 | C stretches both hands |  |  |
| 178 | C does the exercise |  | C stands straight |
| 179 | C stretches hands |  | C stands straight |

## 两者都答错

题目 `c5004075-e154-4bb8-baea-e41915190319`

**问题**：Describe the central theme of the video and the sequence in which c goes through the activity. focus on the primary objective of the video and the main tools/processes used by c, rather than listing the detailed actions step-by-step.

- A：Currently, c is in the process of making a delicious cake.
- B：Currently, c is diligently making a delicious pie in the kitchen.
- C：C is making a sandwich.
- D：Currently, c is in the process of making a delicious salad.
- E *：C is making a pizza.

| 读者输入 | 行数 | 读者答案 | 是否正确 |
|---|---|---|---|
| 不给观察 | 0 | C | 错 |
| SCRIPT 保留的 LaViLa 字幕 | 163 | B | 错 |
| 全部 LaViLa 字幕 | 163 | B | 错 |
| 人工叙述（第一位） | 57 | B | 错 |
| 人工叙述（第二位） | 76 | B | 错 |
| 人工叙述（两位合并） | 133 | B | 错 |

| 秒 | LaViLa 字幕 | 人工叙述（第一位） | 人工叙述（第二位） |
|---|---|---|---|
| 0 | C presses the paper |  |  |
| 1 | C picks a towel | C walks towards the oven | C rubs her hands |
| 2 | C picks a packet of ingredients. | C moves the towel on the oven | C extends the towel |
| 3 | C opens a drawer |  | C opens the oven |
| 4 | C opens the drawer | C opens the oven |  |
| 5 | C moves the clothes in the drawer. | C removes the tray from the oven | C removes the tray from the oven |
| 6 | C picks up a cooking pot |  |  |
| 7 | C takes the cleaning cloth |  |  |
| 8 | C picks a tray of pictures. |  | C closes the oven |
| 9 | C picks up a tray of cloth from the stool | C closes the oven door |  |
| 10 | C moves the tray on the table. | C puts the tray on the table | C puts the tray on the table |
| 11 | C picks a tray |  | C opens the drawer |
| 12 | C walks towards the kitchen | C walks across the kitchen |  |
| 13 | C opens a drawer | C opens the drawer |  |
| 14 | C picks a toothpick from the drawer | C picks up the parchment paper from the drawer | C picks the paper from the drawer / C unrolls the paper |
| 15 | C drops the cloth on the table. |  |  |
| 16 | C folds the fabric | C tears the parchment paper | C cuts the paper |
| 17 | C picks a cloth | C puts the parchment paper in the drawer | C drops the paper role in the drawer |
| 18 | C puts the wipe towel on the drawer | C closes the drawer | C closes the drawer / C puts the paper on the tray |
| 19 | C puts the cloth aside | C puts the parchment paper on the tray |  |
| 20 | C folds the bedsheet |  |  |
| 21 | C folds the cloth |  |  |
| 22 | C walks towards the table | C walks across the kitchen | C moves to the counter |
| 23 | C walks around the kitchen |  |  |
| 24 | C moves a bowl towards the sink |  | C adjusts the camera |
| 25 | C moves the bowl |  |  |
| 26 | C puts container on the sink |  | C touches the dough in the bowl |
| 27 | C throws the dough in the basin |  |  |
| 28 | C moves the bowl to the bowl | C takes dough from the bowl |  |
| 29 | C shakes the bowl of water |  |  |
| 30 | C picks the paper |  | C scoops flour from the bag |
| 31 | C picks a nylon paper from the countertop | C picks flour from the packet | C rubs the flour on her hands / C cuts the dough |
| 32 | C places the flour on the bowl | C applies flour on the dough |  |
| 33 | C picks a bowl | C picks dough from the bowl |  |
| 34 | C moves the baking board |  |  |
| 35 | C picks the bread |  |  |
| 36 | C removes the leftover dough from the bowl |  |  |
| 37 | C picks the plate |  |  |
| 38 | C picks the bread |  |  |
| 39 | C holds the dough |  |  |
| 40 | C picks the tray |  | C transfers the dough to the left hand |
| 41 | C places the bowl of flour on the countertop. |  |  |
| 42 | C wipes the hand |  |  |
| 43 | C wipes the plastic container |  |  |
| 44 | C picks a baking peel |  | C picks the spatula from the counter top |
| 45 | C picks a ginger | C picks up the spatula | C puts the spatula on the bowl |
| 46 | C picks a dough | C puts the spatula on the bowl |  |
| 47 | C wipes hands with the tissue |  | C rolls the dough on her hands |
| 48 | C wipes the counter top with the tissue paper. |  | C rubs her hand on the flour on the counter top / C scoops flour from the bag |
| 49 | C puts the piece of paper aside | C picks flour from the packet |  |
| 50 | C picks the paper |  |  |
| 51 | C wipes hands with a kitchen paper | C applies the dough with flour | C spreads the flour on the dough / C rolls the dough on her hands |
| 52 | C folds the hands |  |  |
| 53 | C presses the paste out onto the paper |  | C puts the dough on the counter top / C picks the dough from the counter top |
| 54 | C picks a piece of stone | C puts the dough on the kitchen counter |  |
| 55 | C removes the plastic container. |  | C rubs her hand on the flour on the counter top |
| 56 | C wipes a wooden slab with a wipe |  | C puts the dough on the counter top |
| 57 | C puts the seal on the sink |  | C scoops flour from the bag |
| 58 | C picks the phone | C picks up flour from the packet |  |
| 59 | C moves a paper |  |  |
| 60 | C moves the paper bag |  |  |
| 61 | C picks the paper | C pours the flour on the kitchen counter | C spreads the flour on the counter top |
| 62 | C wipes the dough |  | C picks the dough roller from the counter top |
| 63 | C removes the rolling board from the sink | C picks up the rolling pin |  |
| 64 | C puts the dough roller on the table |  | C flattens the dough with the dough roller |
| 65 | C picks up the container | C flattens the dough with the rolling pin | C puts the salt aside |
| 66 | C picks up a tin | C picks up the glass jar |  |
| 67 | C picks the container |  |  |
| 68 | C picks the tin |  |  |
| 69 | C picks the glass bowl | C puts the glass jar on the kitchen counter |  |
| 70 | C picks a jar |  |  |
| 71 | C puts the glass on the sink counter |  | C flattens the dough with the dough roller |
| 72 | C rolls dough | C flattens the dough with the rolling pin |  |
| 73 | C turns the dough roll |  |  |
| 74 | C adjusts the dough roller |  |  |
| 75 | C adjusts the dough roll |  |  |
| 76 | C rolls dough |  |  |
| 77 | C takes the dough |  | C puts the dough roller on the counter top |
| 78 | C picks a dough from the countertop | C puts the rolling pin on the kitchen counter |  |
| 79 | C picks up the dough | C picks up the dough | C turns the dough |
| 80 | C picks a paper | C puts the dough on the kitchen counter |  |
| 81 | C folds the pastry |  | C touches the dough |
| 82 | C puts the paper down |  |  |
| 83 | C picks the dough | C picks up the rolling pin | C picks the dough roller from the counter top |
| 84 | C places the rolling pin on the countertop | C flattens the dough with the rolling pin | C flattens the dough with the dough roller |
| 85 | C rolls the dough |  |  |
| 86 | C turns the dough |  |  |
| 87 | C puts the dough roll down | C puts the rolling pin on the kitchen counter | C puts the dough roller on the counter top |
| 88 | C closes the dish | C picks up the dough | C lifts the dough from the counter top |
| 89 | C picks the dough |  |  |
| 90 | C wipes the baking sheet with the towel |  | C rubs his hand on the flour on the counter top |
| 91 | C presses dough on the pastry board | C puts the dough on the kitchen counter | C puts the flour on the counter top / C adjusts the dough |
| 92 | C spreads dough on the pastry board |  |  |
| 93 | C picks the rolling pin | C picks up the rolling pin | C picks the dough roller from the counter top |
| 94 | C moves doughs on the countertop. | C flattens the dough with the rolling pin | C flattens the dough with the dough roller |
| 95 | C rolls a dough |  |  |
| 96 | C puts the dough on the countertop |  |  |
| 97 | C holds the dough |  |  |
| 98 | C picks the dough |  |  |
| 99 | C picks the wood on the wood cutting board |  | C straightens the dough |
| 100 | C picks dough |  | C scoops flour from the bag |
| 101 | C picks a paper from the counter top | C picks flour from the packet | C extends the bowl |
| 102 | C picks the paper |  |  |
| 103 | C picks a plastic plate |  | C spreads the flour on the dough roller |
| 104 | C picks the dough | C applies flour on the rolling pin |  |
| 105 | C moves the dough |  |  |
| 106 | C puts the dough on the brush | C flattens the dough with the rolling pin | C flattens the dough with the dough roller |
| 107 | C picks the dough |  |  |
| 108 | C puts the rolling pin on the wooden board |  |  |
| 109 | C picks the rolling pin from the table |  | C extends the knife |
| 110 | C picks the grinding pin |  |  |
| 111 | C holds the dough |  | C flattens the dough with the dough roller |
| 112 | C picks dough |  |  |
| 113 | C drops the dough on the countertop. |  |  |
| 114 | C flattens the dough |  |  |
| 115 | C puts the dough on the counter top |  |  |
| 116 | C places the dough roll on the counter top |  |  |
| 117 | C puts the dough rolling stick in the tray |  |  |
| 118 | C closes the oven |  |  |
| 119 | C picks a dough roll |  |  |
| 120 | C places the doughs on the tray. |  |  |
| 121 | C folds the dough |  |  |
| 122 | C picks the rolling pin |  | C puts the flour on the counter top |
| 123 | C puts a wooden spatula on the table | C puts the rolling pin on the kitchen counter |  |
| 124 | C cuts the dough | C picks up the dough | C straightens the dough |
| 125 | C rolls the paper |  |  |
| 126 | C moves the wooden sponge on the kitchen table |  | C picks the knife from the counter top |
| 127 | C picks a rolling pin from the counter top | C picks up the knife |  |
| 128 | C picks up a roll of dough |  |  |
| 129 | C picks a roll |  |  |
| 130 | C picks a rolling pin from the table |  | C puts the knife on the container / C puts the knife on the container |
| 131 | C moves the knife. |  |  |
| 132 | C puts the dough in the container | C puts the knife on the container | C picks the knife from the counter top |
| 133 | C picks up a knife | C picks up a knife from the kitchen counter |  |
| 134 | C picks the knife |  | C removes the dough with the knife |
| 135 | C picks the rolling stick | C lifts up the dough with the knife |  |
| 136 | C cuts the bread |  |  |
| 137 | C covers the countertop | C puts the knife on the kitchen counter | C drops the knife on the counter top |
| 138 | C cuts the piece of wood | C lifts up the dough | C lifts the dough from the counter top |
| 139 | C presses the cheese |  |  |
| 140 | C puts the spice in the chaff |  |  |
| 141 | C moves the paper |  | C turns the dough |
| 142 | C takes the dough | C puts the dough on the kitchen counter |  |
| 143 | C picks a sheet of paper |  | C scoops flour from the bag |
| 144 | C picks a nylon paper | C picks flour from the packet |  |
| 145 | C picks a dough | C pours flour on the dough | C spreads the flour on the dough |
| 146 | C pushes a dough |  | C rubs the floor on his hand on the counter top |
| 147 | C presses the dough on the bread |  | C adjusts the dough |
| 148 | C rubs the dough with her hands. |  |  |
| 149 | C puts the board on the countertop. |  | C touchers the dough |
| 150 | C spreads a dough on the container |  |  |
| 151 | C presses the dough |  |  |
| 152 | C spreads the ingredients on the dough |  |  |
| 153 | C cuts the dough with a spatula |  |  |
| 154 | C picks the container | C moves the container | C extends the bottle |
| 155 | C picks the dough | C picks up the rolling pin | C picks the dough roller from the counter top |
| 156 | C picks the dough from the board | C flattens the dough with the rolling pin | C flattens the dough with the dough roller |
| 157 | C opens the dough press |  |  |
| 158 | C presses the dough on the rolling board with the dough roller |  |  |
| 159 | C adjusts the dough |  |  |
| 160 | C places the dough roll on the table |  |  |
| 161 | C places the dough on the rolling board |  |  |
| 162 | C picks a rolling pin on the table |  |  |
| 163 | C picks the rolling stick |  |  |
| 164 | C picks up the rolling pin |  | C straightens the dough |
| 165 | C picks the rolling pin on the table |  | C flattens the dough with the dough roller |
| 166 | C picks the rolling pin |  |  |
| 167 | C cuts the wood |  |  |
| 168 | C picks the rolling stick from the chopping board |  |  |
| 169 | C drops the chopping board in the sink. |  |  |
| 170 | C moves the dough |  |  |
| 171 | C lifts the dough |  |  |
| 172 | C puts the rolling stick on the cooking pan |  |  |
| 173 | C adjusts the dough roller |  |  |
| 174 | C picks a dough roll |  |  |
| 175 | C picks a paper |  |  |
| 176 | C picks a wooden dough roller |  |  |
| 177 | C places the dough roll on the kitchen slab |  |  |
| 178 | C picks up the rolling board from the kitchen counter |  |  |
| 179 | C picks the chopping board from the kitchen counter |  |  |

## 两者都答对

题目 `6472e377-b65c-461a-a750-9b28a673dc86`

**问题**：What are the main components involved during the process of tidying and organizing the kitchen in this video?

- A：Washing the dishes.** this is not correct because the person in the video does not wash any dishes.
- B：Cooking.** this is not correct because the person in the video does not cook anything.
- C：Setting the table.** this is not correct because the person in the video does not set the table.
- D *：**putting away utensils, cleaning up the counter, and organizing the fridge.**
- E：Taking out the trash.** this is not correct because the person in the video does not take out the trash.

| 读者输入 | 行数 | 读者答案 | 是否正确 |
|---|---|---|---|
| 不给观察 | 0 | D | 对 |
| SCRIPT 保留的 LaViLa 字幕 | 60 | D | 对 |
| 全部 LaViLa 字幕 | 180 | D | 对 |
| 人工叙述（第一位） | 79 | D | 对 |
| 人工叙述（第二位） | 61 | D | 对 |
| 人工叙述（两位合并） | 140 | D | 对 |

| 秒 | LaViLa 字幕 | 人工叙述（第一位） | 人工叙述（第二位） |
|---|---|---|---|
| 0 | C closes the tap | C takes the spoon from her left hand with her right hand. | C closes the tap. |
| 1 | C picks the chopsticks from the sink. |  |  |
| 2 | C picks the decoration pieces | C puts the chopstick in her left hand in a chopstick rack. / C puts the spoon in her right hand in a cutlery rack. | C puts the spoon a spoon holder. |
| 3 | C picks up a spray bottle on the kitchen cabinet |  | C puts the chopstick in a chopstick holder. |
| 4 | C puts water on the sink |  |  |
| 5 | C shakes the lid of the bowl in her hands. | C carries the bowl in the sink with both hands. / C pours out the water in the bowl into the sink with both hands. | C rinses the plastic tin. |
| 6 | C opens the tap | C turns on the tap with her right hand. / C rinses the bowl in her left hand under the sink. |  |
| 7 | C washes the container | C turns off the tap with her right hand. |  |
| 8 | C picks a plastic container | C takes the bowl from her left hand with her right hand. / C shakes the bowl with her right hand. |  |
| 9 | C adjusts the sink tap | C turns off the electronic scale on the counter top with her left hand. |  |
| 10 | C turns on the blender |  | C clicks on the weighing scale. |
| 11 | C picks the blender jar | C takes the electronic scale from the counter top with her left hand. | C takes the weighing scale. |
| 12 | C picks the lid | C shakes the bowl with her right hand. |  |
| 13 | C pours soap from the bottle into the sink |  |  |
| 14 | C walks around the room | C walks towards a kitchen cabinet. |  |
| 15 | C walks around the kitchen |  |  |
| 16 | C walks to the kitchen |  |  |
| 17 | C opens the cabinet | C opens the kitchen cabinet with her right hand. | C opens a kitchen cabinet. |
| 18 | C opens the cabinet |  |  |
| 19 | C picks the container in the cabinet |  |  |
| 20 | C picks a plate from the cabinet | C puts the electronic scale inside the cabinet with her left hand. | C puts the weighing scale in the kitchen cabinet. |
| 21 | C picks a plastic plate from the cabinet with his right hand. |  |  |
| 22 | C picks a bowl from the cabinet | C puts the glass bowl on the electronic scale inside the cabinet with her right hand. | C puts the plastic tin in the kitchen cabinet. |
| 23 | C picks the bowl |  |  |
| 24 | C places the plastic bowl on the cabinet. |  |  |
| 25 | C puts the glass jug in the cabinet |  | C touches a kitchen cloth in the lower shelf of the cabinet. |
| 26 | C closes the cabinet | C closes the cabinet with her right hand. |  |
| 27 | C opens the cabinet |  |  |
| 28 | C opens a cabinet |  | C closes the kitchen cabinet. |
| 29 | C walks around the room |  |  |
| 30 | C walks to the sink. |  | C walks to the kitchen sink area. |
| 31 | C walks towards the sink. |  |  |
| 32 | C picks up a container of ingredients from the sink. | C picks a jar from the counter top next to the sink with her left hand. | C takes a tin on the sink slab. |
| 33 | C moves towards the kitchen |  |  |
| 34 | C opens a cabinet | C opens a kitchen cabinet with her right hand. | C opens the kitchen cabinet. |
| 35 | C opens the kitchen cabinet |  | C puts the tin in the cabinet. |
| 36 | C puts the bottle of oil in the cabinet | C puts the jar inside the kitchen cabinet with her left hand. |  |
| 37 | C moves to the kitchen cabinet. |  |  |
| 38 | C moves the leg. | C closes the kitchen cabinet with her right hand. | C closes the cabinet. |
| 39 | C moves the jug |  |  |
| 40 | C puts the sieve in the mixer | C adjusts an air fryer with both hands. |  |
| 41 | C pushes the rice cooker |  |  |
| 42 | C picks the wire cutter | C picks an adapter from the counter top with her left hand. |  |
| 43 | C removes the machine lid. | C takes the adapter from his left hand with his right hand. / C pulls out a plug from the adapter in his right hand with his left hand. |  |
| 44 | C removes the paper |  |  |
| 45 | C picks the phone. | C puts the adapter in a socket on the wall with her right hand. | C plugs in the the socket in the switch. |
| 46 | C adjusts the electric switch |  |  |
| 47 | C adjusts the socket |  |  |
| 48 | C switches off the other kettle |  |  |
| 49 | C picks the microwave |  |  |
| 50 | C walks around the kitchen |  |  |
| 51 | C walks towards the sink |  | C walks around the kitchen. |
| 52 | C walks around the room. |  |  |
| 53 | C puts the knife on the sink. |  |  |
| 54 | C picks the wooden spoon | C carries a rolling pin from the top of a chopping board with her right hand. / C carries the chopping board with a knife on it from the counter top with her left hand. | C  takes a rolling pin. |
| 55 | C removes the knife. | C takes the knife on the the chopping board in her left hand with her right hand. | C takes a chopping board. / C takes a knife. |
| 56 | C walks to the sink. |  |  |
| 57 | C walks to the kitchen sink | C walks towards a dinning table. |  |
| 58 | C holds the tray |  | C walks to the dining area. |
| 59 | C wipes the tray | C drops the chopping board on the dinning table with her left hand. | C puts the chopping board on the dining table. |
| 60 | C picks knife | C drops the knife on the chopping board with her right hand. | C puts the knife on the chopping board. |
| 61 | C picks the wooden flat cooking stick from the board | C drops the rolling pin on the chopping board with her right hand. | C puts the rolling pin on the chopping board. |
| 62 | C picks the plate |  |  |
| 63 | C drops the seal tape on the table | C picks up a piece of serviette from the dinning table with her left hand. | C takes a serviette on the dining table. |
| 64 | C puts the mirror on the table |  |  |
| 65 | C walks to the kitchen. |  |  |
| 66 | C walks towards the sink |  | C walks to the dustbin. |
| 67 | C throws the nylon paper in the trash bin | C throws the piece of serviette in a dustbin with her left hand. | C throws the serviette in the dustbin. |
| 68 | C walks around |  |  |
| 69 | C walks to the counter top. |  |  |
| 70 | C walks towards the sink |  |  |
| 71 | C walks towards the kitchen |  |  |
| 72 | C walks to the sink. |  |  |
| 73 | C walks to the sink. |  |  |
| 74 | C looks at the phone |  |  |
| 75 | C moves her hand |  | C walks near the kitchen sink. |
| 76 | C picks up a bowl from the table | C touches a chopping board with his right hand. | C touches a chopping board. |
| 77 | C picks a paper on a table | C adjusts some racks with both hands. | C touches the spoon holder. / C touches the chopsticks holder. |
| 78 | C opens a cabinet |  |  |
| 79 | C picks a pot from the kitchen slab. | C lifts the lid off a pot with her left hand. | C touches a saucepan lid. |
| 80 | C puts the pot on the cooker | C carries a pot from a bigger pot with her right hand. | C opens the saucepan. |
| 81 | C places the pot on the table | C puts the lid of the pot in the bigger pot with her left hand. | C takes out a saucepan from the big saucepan. |
| 82 | C picks a pot lid |  | C puts the saucepan lid in the big saucepan. |
| 83 | C walks to the kitchen | C walks towards the sink. / C takes the pot from her right hand with her left hand. |  |
| 84 | C puts the pot in the sink |  | C opens the kitchen tap. |
| 85 | C washes the pot with her hands | C turns on the tap with her right hand. / C rinses the pot in her left hand with her right hand. | C washes the small saucepan. |
| 86 | C washes the pot |  |  |
| 87 | C washes the pot with both hands |  |  |
| 88 | C washes the pot with the sponge |  |  |
| 89 | C washes the bowl with the sponge |  |  |
| 90 | C closes the tap | C turns off the tap with her right hand. | C closes the tap. |
| 91 | C opens the tap |  |  |
| 92 | C pours water from the jug into the sink | C pours out the water in the pot into the sink with both hands. |  |
| 93 | C fetches water with the pot | C turns on the tap with her right hand. |  |
| 94 | C rinses the pot with water from the tap. | C rinses the pot in her left hand with her right hand. | C opens the tap. |
| 95 | C washes the pot |  |  |
| 96 | C opens the tap | C turns off the tap with her right hand. | C washes the saucepan. / C closes the tap. |
| 97 | C pours water from the container into the sink | C pours out the water in the pot into the sink with both hands. |  |
| 98 | C puts water in the water |  |  |
| 99 | C puts the pot on the sink | C puts the pot on the counter top with her left hand. |  |
| 100 | C picks a pot from the sink. |  | C puts the saucepan on the sink slab. |
| 101 | C picks up a pot from the sink |  |  |
| 102 | C carries the pot from the kitchen slab. |  |  |
| 103 | C walks to the kitchen |  |  |
| 104 | C walks towards the sink | C walks towards a fridge. | C walks to the fridge. |
| 105 | C walks towards the counter |  | C walks to the fridge. |
| 106 | C opens a fridge. | C opens a fridge with her right hand. | C opens the fridge. |
| 107 | C opens the fridge |  |  |
| 108 | C puts the dish on the refrigerator |  |  |
| 109 | C picks a bottle of milk | C takes a bowl out of the fridge with her left hand. |  |
| 110 | C picks the container from the fridge | C takes the bowl from her left hand with her right hand |  |
| 111 | C picks a container |  |  |
| 112 | C picks a bottle of juice. |  |  |
| 113 | C walks around the kitchen |  |  |
| 114 | C moves the bowl. | C drops the bowl on the counter top with her right hand. |  |
| 115 | C moves a container |  |  |
| 116 | C opens the fridge |  | C walks to the fridge. |
| 117 | C opens fridge |  |  |
| 118 | C picks a bottle |  |  |
| 119 | C picks a packet of salad | C takes a nylon of leeks out of the fridge with her left hand. | C takes polythene bags of onions in the fridge. |
| 120 | C picks a sachet of cheese |  |  |
| 121 | C moves the nylon of foodstuff in the fridge with her left hand. | C takes the nylon of leeks from her left hand with her right hand. |  |
| 122 | C picks the nylon paper |  |  |
| 123 | C picks the plate |  |  |
| 124 | C picks a container of food |  |  |
| 125 | C picks a pack of orange from the fridge | C takes a pack of garlic from the fridge with her left hand. |  |
| 126 | C picks a pack of food | C closes the fridge with her left hand. |  |
| 127 | C puts the packet of cabbage in the fridge |  |  |
| 128 | C picks a packet of meat from the fridge |  | C closes the fridge. |
| 129 | C walks around the kitchen |  |  |
| 130 | C shakes the packet |  |  |
| 131 | C wraps the paper | C drops the pack of garlic on the counter top with her left hand. / C drops the nylon of leeks on the counter top with her right hand. |  |
| 132 | C adjusts a paper |  | C puts the polythene bags on the kitchen slab. |
| 133 | C moves the plastic container. |  |  |
| 134 | C puts the pot on the sink. | C adjusts the bowl on the counter top with her left hand. / C adjusts the pot on the counter top with her right hand. | C arranges the saucepan on the kitchen slab. |
| 135 | C picks the plastic container from the counter. |  |  |
| 136 | C walks towards a counter top |  |  |
| 137 | C opens the fridge |  |  |
| 138 | C opens a fridge | C opens the fridge with her right hand. | C opens the fridge. |
| 139 | C opens the fridge |  |  |
| 140 | C picks a paper |  |  |
| 141 | C picks the foodstuff |  |  |
| 142 | C picks a container |  |  |
| 143 | C picks a vegetable from the fridge | C brings out a nylon of celery from the fridge with her right hand. |  |
| 144 | C picks the cabbage |  |  |
| 145 | C picks up a container of salad |  |  |
| 146 | C closes the fridge | C closes the fridge with her left hand. |  |
| 147 | C opens the cabinet. |  | C closes the fridge. |
| 148 | C walks around |  |  |
| 149 | C walks towards the kitchen. | C takes the nylon of celery from her right hand with her left hand. | C walks near the kitchen slab. |
| 150 | C picks the pack of pasta | C drops the nylon of celery on the counter top with her left hand. |  |
| 151 | C picks the pepper |  |  |
| 152 | C picks a packet of carrot |  |  |
| 153 | C picks a plastic container |  |  |
| 154 | C picks a container of vegetable from the window with her right hand. | C takes a chopping board from the wall on the countertop with her right hand. | C takes a chopping board. |
| 155 | C puts the wooden board in the cupboard |  |  |
| 156 | C cuts the tissue paper from the roll |  |  |
| 157 | C cuts the tissue paper | C carries the chopping board with both hands to the sink. |  |
| 158 | C cuts the towel |  |  |
| 159 | C closes the kitchen sink tap | C turns on the tap at the sink with her right hand. | C opens the kitchen tap. |
| 160 | C opens the sink tap |  | C washes the chopping board. |
| 161 | C washes the chopping board with the dish washing detergent | C rinses the chopping board in her left hand with her right hand. |  |
| 162 | C cleans the board with the sponge |  |  |
| 163 | C cleans the chopping board with a sponge |  |  |
| 164 | C moves the chopping board on the sink |  |  |
| 165 | C holds chopping board |  |  |
| 166 | C scrubs the chopping board with a sponge |  |  |
| 167 | C opens the tap | C turns off the tap with her right hand. | C closes the tap. |
| 168 | C removes a paper from the sink | C shakes off the water on the chopping board with both hands. |  |
| 169 | C picks the tissue |  |  |
| 170 | C picks the chopping board from the counter |  |  |
| 171 | C picks the chopping board from the countertop | C places the chopping board on the counter top with both hands. | C puts the chopping board on the kitchen slab. |
| 172 | C moves the chopping board |  |  |
| 173 | C walks around |  |  |
| 174 | C picks the lid | C touches the bowl on the counter top with both hands. |  |
| 175 | C moves the hands |  |  |
| 176 | C closes the cabinet door. |  |  |
| 177 | C  closes the water tap |  | C wipes hands. |
| 178 | C picks the cover |  |  |
| 179 | C picks a piece of flower | C takes a spoon from a cutlery rack with her left hand. | C takes a spoon. |
