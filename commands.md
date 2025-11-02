docker run --rm `
  -v "${PWD}\input_videos:/app/input_videos" `
  -v "${PWD}\output_videos:/app/output_videos" `
  -v "${PWD}\models:/app/models" `
  basketball-analysis `
  input_videos/video_3.mp4 --output_video output_videos/video_3_result.avi --stub_path stubs