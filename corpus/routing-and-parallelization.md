# Routing and parallelization

Routing classifies an input and sends it to a specialized follow-up path, for example sending easy questions to a smaller model and hard ones to a more capable one, or separating refund requests from technical support.

Parallelization runs independent subtasks at the same time (sectioning) or runs the same task several times for diverse answers (voting). Calls that wait on the network are I/O bound, so threads or async are sufficient; the speed-up is limited by the slowest worker.
